"""Development-only experiments. The predictor has no access to reference masks."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import cv2 as cv
import numpy as np
from .classical import TRIALS, segment
from .reference import ROOT, dataset, photo, load, record, verify, union, digest

CONFIG = ROOT/'configs/phase4.json'


def choose(rows, key=None):
    dev = [r for r in rows if r['split']=='dev']
    if len(dev)!=88:
        raise ValueError('Expected 88 dev images')
    if key:
        dev = [r for r in dev if r['id']==key]
        if not dev:
            raise ValueError('Choose a valid DEV image. Evaluation is locked.')
    return dev


def score(actual,pred):
    if actual.shape!=pred.shape:
        raise ValueError('Mask sizes differ')
    a,b = actual>0,pred>0
    tp = int((a&b).sum())
    fp = int((~a&b).sum())
    fn = int((a&~b).sum())
    return dict(tp=tp,fp=fp,fn=fn,iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,
                dice=2*tp/(2*tp+fp+fn) if tp+fp+fn else 1.)


def save(path,im):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not cv.imwrite(str(path),im):
        raise OSError(path)


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def panel(im,label):
    bgr = cv.cvtColor(im,cv.COLOR_GRAY2BGR) if im.ndim==2 else im
    out = cv.resize(bgr,(300,300),interpolation=cv.INTER_AREA)
    out = cv.copyMakeBorder(out,38,0,0,0,cv.BORDER_CONSTANT,value=(54,38,20))
    cv.putText(out,label,(9,25),0,.56,(245,248,250),1,cv.LINE_AA)
    return out


def visual(im,truth,pred,key,t,iou):
    err = (im*.22).astype(np.uint8)
    a,b = truth>0,pred>0
    err[a&b] = (95,201,49)
    err[~a&b] = (60,53,250)
    err[a&~b] = (255,151,35)
    return np.hstack([panel(im,key),panel(truth,'SAM reference'),
                      panel(pred,t+'    IoU %.3f'%iou),panel(err,'Green hit / red extra / blue miss')])


def revision():
    try:
        return subprocess.check_output(['git','rev-parse','--short','HEAD'],cwd=ROOT,
                                       stderr=subprocess.DEVNULL,text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        return 'unknown'


def summary(t,rows):
    tp,fp,fn = (sum(r[k] for r in rows) for k in ('tp','fp','fn'))
    vals = [r['iou'] for r in rows]
    return dict(trial=t,method=TRIALS[t][1],images=len(rows),mean_iou=round(float(np.mean(vals)),6),
                median_iou=round(float(np.median(vals)),6),
                mean_dice=round(float(np.mean([r['dice'] for r in rows])),6),
                precision=round(tp/(tp+fp),6) if tp+fp else '',
                recall=round(tp/(tp+fn),6) if tp+fn else '',
                mean_ms=round(float(np.mean([r['ms'] for r in rows])),3),
                empty_predictions=sum(r['tp']+r['fp']==0 for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',help='Optional dev preview ID')
    parser.add_argument('--trial',choices=TRIALS,help='Omit to run all methods')
    parser.add_argument('--show',action='store_true',help='Show a single image after prediction')
    args = parser.parse_args()
    if args.show and not args.image:
        parser.error('--show requires --image')
    rows = choose(dataset(),args.image)
    methods = [args.trial] if args.trial else list(TRIALS)
    cfg = json.loads(CONFIG.read_text())
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    mode = 'preview' if args.image else 'runs'
    out = ROOT/'outputs/phase4'/mode/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    for path in [CONFIG,Path(__file__),ROOT/'src/classical.py',ROOT/'metadata/splits.csv']:
        shutil.copyfile(path,out/path.name)
    print('Output:',out,flush=True)
    records = {t:[] for t in methods}
    ref_hash = hashlib.sha256()
    for i,row in enumerate(rows,1):
        key = row['id']
        im = photo(row)
        # Prediction first. Neither prompts nor reference pixels are inputs.
        preds = {}
        for t in methods:
            start = perf_counter()
            pred = segment(im,t,cfg)
            ms = (perf_counter()-start)*1000
            preds[t] = pred,ms
            save(out/t/'masks'/(key+'.png'),pred)
        if record(row,True).exists() or not record(row).exists():
            raise ValueError('Unfinished dev annotation: '+key)
        doc = load(row)
        verify(row,doc)
        truth = union(doc['eggs']).astype(np.uint8)*255
        ref_hash.update(key.encode()+truth.tobytes())
        for t,(pred,ms) in preds.items():
            stats = score(truth,pred)
            records[t].append(dict(id=key,scene=row['scene'],ms=round(ms,4),**stats))
            view = visual(im,truth,pred,key,t,stats['iou'])
            save(out/t/'review'/(key+'.jpg'),view)
            if args.show:
                cv.imshow('Press any key for next trial',view)
                cv.waitKey(0)
                cv.destroyAllWindows()
        if i%10==0 or i==len(rows):
            print(f'Processed {i}/{len(rows)}',flush=True)
    results = []
    for t in methods:
        per = sorted(records[t],key=lambda r:r['iou'])
        write_csv(out/t/'per_image.csv',per)
        results.append(summary(t,per))
        if not args.image:
            worst = [cv.imread(str(out/t/'review'/(r['id']+'.jpg'))) for r in per[:4]]
            save(out/t/'worst.jpg',np.vstack(worst))
    write_csv(out/'summary.csv',results)
    rev = revision()
    split = digest(ROOT/'metadata/splits.csv')
    details = dict(opencv=cv.__version__,numpy=np.__version__,base_commit=rev,split_sha256=split,
                   reference_sha256=ref_hash.hexdigest(),code_sha256=digest(ROOT/'src/classical.py'),
                   config_sha256=digest(CONFIG),method_order=methods,mode=mode)
    (out/'run.json').write_text(json.dumps(details,indent=2),encoding='utf8')
    if not args.image:
        logs=[]
        for s in results:
            t=s['trial']
            parent,change,reason=TRIALS[t]
            params={k:v for k,v in cfg.items() if k not in ('ellipse','refinement')}
            if t in ('T06','T07'):
                params={'blur':cfg['blur'],**cfg['ellipse']}
                if t=='T07':
                    params.update(cfg['refinement'])
            worst=sorted(records[t],key=lambda r:r['iou'])[:3]
            logs.append(dict(trial=t,parent=parent,reason=reason,change=change,
                        parameters=json.dumps(params),commit=rev,split_version=split,
                        dev_iou=s['mean_iou'],dev_dice=s['mean_dice'],precision=s['precision'],
                        recall=s['recall'],examples=' '.join(r['id'] for r in worst),
                        decision='pending review',reason_for_decision=''))
        write_csv(out/'trial_log.csv',logs)
    for s in results:
        print(s['trial'],s['method'],'IoU',s['mean_iou'],'Dice',s['mean_dice'])
    print('Completed:',out)


if __name__=='__main__':
    main()
