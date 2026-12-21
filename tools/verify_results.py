"""Recalculate the reported metrics from tracked pixel counts with Python 3.10+."""
import csv
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parents[1]


def read(path):
    with (root / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(rows, expected, name):
    ious, dice = [], []
    tp = fp = fn = 0
    for row in rows:
        t, p, n = [int(row[k]) for k in ("tp", "fp", "fn")]
        require(min(t, p, n) >= 0 and t+p+n <= 640*640, row["id"])
        tp, fp, fn = tp+t, fp+p, fn+n
        ious.append(t/(t+p+n) if t+p+n else 1)
        dice.append(2*t/(2*t+p+n) if t+p+n else 1)
        for key, value in [('iou', ious[-1]), ('dice', dice[-1])]:
            require(abs(float(row[key])-value)<1e-6, row["id"]+" "+key)
    metrics = dict(images=len(rows), mean_iou=mean(ious), median_iou=median(ious),
                   mean_dice=mean(dice), precision=tp/(tp+fp), recall=tp/(tp+fn))
    for key, value in metrics.items():
        require(abs(value-float(expected[key]))<1e-6, name+" "+key)
    print(name, ' '.join(f'{k}={v:.6f}' for k,v in metrics.items()))


def main():
    splits = read('metadata/splits.csv')
    require(len(splits)==len({r['id'] for r in splits})==110, 'IDs')
    scenes = {}
    for split, phase, size in [('dev', 5, 88), ('eval', 6, 22)]:
        ids = {r['id']:r['scene'] for r in splits if r['split']==split}
        scenes[split] = set(ids.values())
        path = f'experiments/phase{phase}-'
        rows = read(path+'per-image.csv')
        require(len(rows)==size and ids=={r['id']:r['scene'] for r in rows}, split)
        summary, = [r for r in read(path+'summary.csv') if r['trial']=='T13']
        check(rows, summary, split)
        if split=='eval':
            groups = read(path+'scenes.csv')
            require({r['scene'] for r in groups}==scenes[split], 'scene table')
            for g in groups:
                check([r for r in rows if r['scene']==g['scene']],g,g['scene'])
    require(scenes['dev'].isdisjoint(scenes['eval']), 'Shared scene')
    print('T13 tables agree with the saved counts. No masks or predictions were recreated.')


if __name__ == '__main__':
    main()
