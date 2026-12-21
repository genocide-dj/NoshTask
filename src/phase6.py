"""Review approved references, then evaluate the frozen T13 on held-out scenes."""
import argparse
from datetime import datetime
import hashlib
import json
from time import perf_counter
import zipfile

import cv2 as cv
import numpy as np

from . import reference as ref
from .advanced import predict
from .check_freeze import check
from .phase4 import revision, save, score, visual, write_csv, panel
from .phase5 import metrics, PREVIOUS_REF, PREVIOUS_SPLIT

ROOT = ref.ROOT
OUT = ROOT / 'outputs/phase6'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def fingerprint(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def partition(rows):
    dev = [r for r in rows if r['split'] == 'dev']
    test = [r for r in rows if r['split'] == 'eval']
    if (len(rows), len(dev), len(test)) != (110, 88, 22):
        raise ValueError('Expected 88 dev and 22 eval')
    for field in ('id', 'sha256', 'scene'):
        if {r[field] for r in dev} & {r[field] for r in test}:
            raise ValueError('Split overlap: ' + field)
    if len({r['id'] for r in rows}) != 110:
        raise ValueError('Duplicate image ID')
    return dev, test


def approved(row):
    if ref.record(row, True).exists() or not ref.record(row).exists():
        raise ValueError('Check pending/missing annotation: ' + row['id'])
    doc = ref.load(row)
    ref.verify(row, doc)
    return doc['eggs']


def union_mask(items):
    return ref.union(items).astype(np.uint8) * 255


def review_panel(im, items, key):
    overlay = im.copy()
    colors = [(40, 60, 245), (30, 215, 80), (245, 150, 20), (215, 50, 200)]
    for i, item in enumerate(items):
        mask = ref.unpack(item)
        colour = colors[i % len(colors)]
        overlay[mask] = .48 * overlay[mask] + .52 * np.array(colour)
        contours = cv.findContours(mask.astype('uint8'), cv.RETR_EXTERNAL,
                                   cv.CHAIN_APPROX_SIMPLE)[0]
        cv.drawContours(overlay, contours, -1, colour, 3)
    return np.hstack([panel(im, key), panel(overlay, f'SAM instances: {len(items)}')])


def preflight(review):
    check(ROOT)
    if fingerprint(ROOT / 'metadata/splits.csv') != PREVIOUS_SPLIT:
        raise ValueError('Split changed')
    dev, test = partition(ref.dataset())
    h = hashlib.sha256()
    for row in dev:
        h.update(row['id'].encode() + union_mask(approved(row)).tobytes())
    if h.hexdigest() != PREVIOUS_REF:
        raise ValueError('Development masks changed. Resolve before evaluation.')
    samples, sheets, counts = [], [], []
    h = hashlib.sha256()
    for row in test:
        key = row['id']
        im = ref.photo(row)
        items = approved(row)
        truth = union_mask(items)
        h.update(key.encode() + truth.tobytes())
        for item in items:
            h.update(ref.unpack(item).tobytes())
        counts.append(dict(id=key, scene=row['scene'], instances=len(items)))
        samples.append((row, im, truth, len(items)))
        if review:
            sheets.append(review_panel(im, items, key))
            print(key, row['scene'], len(items))
    stamp = dict(eval_reference_sha256=h.hexdigest(), dev_reference_sha256=PREVIOUS_REF,
                 freeze_sha256=fingerprint(ROOT / 'configs/frozen.json'),
                 split_sha256=PREVIOUS_SPLIT)
    folder = OUT / 'references'
    marker = folder / 'review.json'
    if review:
        folder.mkdir(parents=True, exist_ok=True)
        write_csv(folder / 'counts.csv', counts)
        for i in range(0, len(sheets), 4):
            save(folder / f'page_{1+i//4:02}.jpg', np.vstack(sheets[i:i+4]))
        marker.write_text(json.dumps(stamp, indent=2), encoding='utf8')
        print('Review the six pages before scoring:', folder)
    elif not marker.exists() or read(marker) != stamp:
        raise ValueError('Run --review and inspect the current masks before scoring.')
    return samples, stamp


def validate_prediction(mask, shape):
    if (mask.shape != shape or mask.dtype != np.uint8 or
            not np.all((mask == 0) | (mask == 255))):
        raise ValueError('Invalid T13 mask')


def chart(rows, path):
    canvas = np.full((115 + 32*len(rows), 1040, 3), 250, np.uint8)

    def label(text, x, y, scale=.55):
        cv.putText(canvas, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, scale,
                   (55, 40, 26), 1, cv.LINE_AA)

    label('Held-out images  /  T13 compared with SAM', 18, 30, .76)
    label('Image       Scene', 18, 70)
    label('Green = IoU      Red = extra / union      Blue = missed / union', 315, 70)
    for i, r in enumerate(rows):
        y = 104 + 32*i
        label(r['id'], 18, y)
        label(r['scene'], 132, y)
        total = sum(r[k] for k in ('tp', 'fp', 'fn'))
        x = 315
        for fraction, colour in [(r['iou'], (95, 180, 44)),
                                 (r['fp']/max(total, 1), (64, 63, 230)),
                                 (r['fn']/max(total, 1), (237, 146, 30))]:
            w = round(620*fraction)
            canvas[y-15:y+3, x:x+w] = colour
            x += w
        label(f"{r['iou']:.1%}", 950, y)
    save(path, canvas)


def describe(r):
    if r['fp'] + r['fn'] == 0:
        return 'Exact match'
    if r['tp'] + r['fp'] == 0:
        return 'Empty prediction'
    if r['tp'] == 0 and r['fn']:
        return 'No overlap'
    return 'Extra pixels dominate' if r['fp'] > r['fn'] else 'Misses dominate' if r['fn'] > r['fp'] else 'Equal errors'


def report(out, rows, summary, groups, dev):
    gap = 100*(summary['mean_iou']-dev['mean_iou'])
    lines = ['# T13 | Held-out segmentation', '',
             'The frozen classical mask is compared with the union of approved SAM instances. '
             'All 22 images count equally for mean IoU and Dice. Precision and recall pool pixels.', '',
             '| Split | Images | Mean IoU | Median IoU | Mean Dice | Precision | Recall |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, s in [('Development', dev), ('Evaluation', summary)] + [(g['scene'], g) for g in groups]:
        values = [s[k] for k in ('mean_iou','median_iou','mean_dice','precision','recall')]
        lines.append(f"| {name} | {s['images']} | " + ' | '.join(
            'undefined' if v == '' else f'{v:.2%}' for v in values) + ' |')
    lines += ['', f'Evaluation minus development mean IoU was {gap:+.2f} percentage points. '
              f"The lowest scene mean was {groups[0]['scene']} across {groups[0]['images']} images. "
              'Scene sizes differ. The largest scene has 12 of the 22 images.',
              '', f"Empty predictions = {summary['empty_predictions']}. Zero overlap on nonempty references = {summary['zero_overlap']}. "
              f"Mean prediction time = {summary['mean_ms']} ms. P95 = {summary['p95_ms']} ms. "
              'Timing excludes reading, scoring and export.', '',
              '![Error fractions](errors.png)', '', '## Lowest overlaps', '',
              'Each row shows the photo, SAM, T13 and pixel errors. Green marks matches, red marks extra pixels and blue marks misses.', '',
              '![Lowest four](worst.jpg)', '']
    for r in rows[:4]:
        lines.append(f"- {r['id']} ({r['scene']}) — IoU {r['iou']:.2%}. {describe(r)}. "
                     f"{r['fp']:,} extra pixels and {r['fn']:,} missed pixels.")
    lines += ['', '## Interpretation', '',
              'Inspect the overlays for background regions mistaken for shells and partial eggs rejected by the ellipse filter. '
              'Pixel counts establish the error direction, not its visual cause. Record observations from the pictures before submission. '
              'For future experiments, inspect candidate rejection on development images for misses and edge leakage for false positives. '
              'Use a new holdout for any revised method.', '',
              'SAM boundaries are a proxy for ground truth. Union overlap cannot establish instance counts or tracking quality. '
              'ChatGPT assisted with evaluation code and automatic report generation.', '',
              'Images and derived overlays from [Fire egg v1](https://universe.roboflow.com/fire-bf7qe/egg-vzhtr/dataset/1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).']
    (out/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf8')


def evaluate(samples, stamp):
    import csv
    with (ROOT/'experiments/phase5-per-image.csv').open(encoding='utf-8-sig', newline='') as f:
        dev = metrics('T13', [{k:float(r[k]) for k in ('tp','fp','fn','ms','iou','dice')}
                               for r in csv.DictReader(f)])
    cfg = read(ROOT/'configs/phase5.json')
    base = read(ROOT/'configs/phase4.json')
    out = OUT / 'runs' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True, exist_ok=False)
    rows, panels = [], {}
    for i, (row, im, truth, count) in enumerate(samples, 1):
        key = row['id']
        start = perf_counter()
        pred, route = predict(im, 'T13', base, cfg)
        elapsed = (perf_counter()-start)*1000
        validate_prediction(pred, im.shape[:2])
        stats = score(truth, pred)
        rows.append(dict(id=key, scene=row['scene'], reference_instances=count,
                         route=route, ms=round(elapsed,4), **stats))
        save(out/'masks'/f'{key}.png', pred)
        panels[key] = visual(im, truth, pred, key, 'T13', stats['iou'])
        save(out/'review'/f'{key}.jpg', panels[key])
        print(f'{i}/{len(samples)} {key}', flush=True)
    rows.sort(key=lambda r:r['iou'])
    summary = metrics('T13', rows)
    groups = [dict(scene=s, **metrics('T13', [r for r in rows if r['scene']==s]))
              for s in sorted({r['scene'] for r in rows})]
    groups.sort(key=lambda g:g['mean_iou'])
    write_csv(out/'scenes.csv', groups)
    write_csv(out/'summary.csv', [summary])
    write_csv(out/'per_image.csv', rows)
    for name, subset in [('worst',rows[:4]), ('best',rows[-4:][::-1])]:
        save(out/f'{name}.jpg', np.vstack([panels[r['id']] for r in subset]))
    chart(rows, out/'errors.png')
    report(out, rows, summary, groups, dev)
    info = dict(**stamp, trial='T13', git_head=revision(), opencv=cv.__version__,
                numpy=np.__version__, threads=cv.getNumThreads(), opencl=cv.ocl.useOpenCL(),
                reviewer_confirmation=True, evaluator_sha256=fingerprint(ROOT/'src/phase6.py'))
    (out/'run.json').write_text(json.dumps(info, indent=2), encoding='utf8')
    archive = out/'Nosh-Phase6-Results.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p != archive:
                z.write(p, p.name)
    print(summary)
    print('Results ZIP:', archive)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--review', action='store_true', help='Only show SAM references in saved sheets')
    group.add_argument('--evaluate', action='store_true', help='Score T13 after reviewing sheets')
    parser.add_argument('--refs-checked', action='store_true', help='Confirm manual reference inspection')
    args = parser.parse_args()
    if args.evaluate != args.refs_checked:
        parser.error('Use --review first, then --evaluate --refs-checked after manual inspection')
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    samples, stamp = preflight(args.review)
    if args.evaluate:
        evaluate(samples, stamp)


if __name__ == '__main__':
    main()
