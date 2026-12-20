"""Validate the Nosh archive and prepare an auditable, scene-grouped split."""
import argparse
import csv
import hashlib
import io
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, data):
    """Allow repeat runs but never replace differing files."""
    if path.exists():
        require(path.read_bytes() == data, f'Conflicting file: {path}')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def validate(rows):
    require(len(rows) == 110, 'Expected 110 rows')
    for field in ('id', 'sha256'):
        require(len({r[field] for r in rows}) == 110, f'Duplicate {field}')
    require(Counter(r['split'] for r in rows) == {'dev': 88, 'eval': 22},
            'Expected 88 dev and 22 eval')
    scenes = {}
    for r in rows:
        name = r['scene']
        require(name and scenes.setdefault(name, r['split']) == r['split'],
                f'Missing or overlapping scene: {name}')
    return len(scenes)


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def prepare(archive):
    with (ROOT/'metadata/groups.csv').open(encoding='utf-8-sig') as f:
        groups = list(csv.DictReader(f))
    count = validate(groups)
    mapping = {r['sha256']: r for r in groups}
    items, previews, hashes = [], {}, {}
    with ZipFile(archive) as z:
        files = [f for f in z.infolist() if f.filename.lower().endswith(('.jpg', '.jpeg', '.png'))]
        require(len(files) == 110, 'Use the original v1 ZIP from the assignment.')
        for f in files:
            require(f.file_size <= 5_000_000, 'Unexpected image size')
            data = z.read(f)
            digest = hashlib.sha256(data).hexdigest()
            require(digest in mapping, f'Unknown or repeated file: {f.filename}')
            row = mapping.pop(digest)
            key = row['id']
            im = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
            require(im is not None and im.shape == (640, 640, 3), f'Invalid image: {key}')
            # Use only a digest-matched ID as the output name, never a ZIP path.
            require(len(key) == 7 and key.startswith('egg_') and key[4:].isdigit(), 'Invalid ID')
            target = ROOT/'data/raw'/f'{key}.jpg'
            save(target, data)
            items.append(dict(**row, source=f.filename, path=target.relative_to(ROOT).as_posix(),
                              width=640, height=640))
            previews[key] = cv.resize(im, (144, 144), interpolation=cv.INTER_AREA)
            gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            tiny = cv.resize(gray, (9, 8), interpolation=cv.INTER_AREA)
            hashes[key] = tiny[:, 1:] > tiny[:, :-1]

    items.sort(key=lambda r: r['id'])
    validate(items)
    require(set((ROOT/'data/raw').iterdir()) == {ROOT/r['path'] for r in items},
            'Unexpected files in data/raw. Move unrelated files outside this folder.')
    splits = [{k: r[k] for k in ('id', 'scene', 'split')} for r in items]
    save(ROOT/'metadata/manifest.csv', table(items))
    save(ROOT/'metadata/splits.csv', table(splits))
    dev = [r for r in items if r['split'] == 'dev']
    ev = [r for r in items if r['split'] == 'eval']
    # Difference hashes help inspect potential leakage. Similarity alone is not proof.
    pairs = [dict(dev=a['id'], evaluation=b['id'],
                  hamming=int(np.count_nonzero(hashes[a['id']] != hashes[b['id']])))
             for a in dev for b in ev]
    pairs.sort(key=lambda r: r['hamming'])
    out = ROOT/'outputs/audit'
    out.mkdir(parents=True, exist_ok=True)
    (out/'closest.csv').write_bytes(table(pairs[:20]))
    for name, rows in [('dev', dev), ('eval', ev)]:
        board = np.full((174 * (len(rows)//11), 11 * 150, 3), 30, np.uint8)
        for i, row in enumerate(sorted(rows, key=lambda r:(r['scene'], r['id']))):
            x, y = i % 11 * 150, i // 11 * 174
            board[y:y+144, x:x+144] = previews[row['id']]
            cv.putText(board, row['id'], (x+4,y+163), 0, .46, (255,255,255), 1, cv.LINE_AA)
        (out/f'{name}.jpg').write_bytes(cv.imencode('.jpg', board)[1].tobytes())
    print(f'Verified {len(items)} unique 640x640 images | {count} scene groups')
    print('Dev: 88 | Eval: 22 | Shared scene groups: 0')
    print('Review outputs/audit and metadata/groups.csv before tuning.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    prepare(args.archive)
