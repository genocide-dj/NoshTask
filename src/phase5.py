"""Development-only comparison of independent classical segmentation trials."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

import cv2 as cv
import numpy as np

from .advanced import predict, TRIALS
from .phase4 import choose, score, write_csv, revision, save, visual, summary as old_summary
from .reference import ROOT, dataset, photo, record, load, verify, union, digest

CONFIG=ROOT/'configs/phase5.json'
BASE=ROOT/'configs/phase4.json'
PREVIOUS_REF='0bd231cdaecd27ac4b9de6c54d399964131290aefa963db27698ae55e5be769c'
PREVIOUS_SPLIT='07040255153d5b76d1e49f6f3a207c8cee5eebb965ccabc98355c0779c27b8b4'


def metrics(t,rows):
    # Use the Phase 4 aggregate formulas. Its method name is replaced below.
    values=old_summary('T00',rows)
    values.update(trial=t,method=TRIALS[t][1],
                  zero_overlap=sum(r['tp']==0 and r['fn']>0 for r in rows),
                  p95_ms=round(float(np.percentile([r['ms'] for r in rows],95)),3))
    return values


def parameters(t,cfg,base):
    parts={'T05':['watershed'],'T08':[],'T09':['adaptive'],'T10':['ellipse'],
           'T11':['ellipse','grabcut'],'T12':['ellipse'],'T13':['ellipse','grabcut']}
    params={k:cfg[k] for k in parts[t]}
    if 'ellipse' in params:
        params['work_size']=cfg['work_size']
    if t in ('T05','T08','T13'):
        params['phase4']=base
    return json.dumps(params,separators=(',',':'))


def finalise(out,results,rows,info,cfg,base):
    summaries,groups,logs=[],[],[]
    full=len(rows)==88
    for t,data in results.items():
        per=sorted(data,key=lambda r:r['iou'])
        write_csv(out/t/'per_image.csv',per)
        summary=metrics(t,per)
        summaries.append(summary)
        print(t, 'mean IoU',summary['mean_iou'],'Dice',summary['mean_dice'],
              'empty',summary['empty_predictions'],'mean ms',summary['mean_ms'])
        if not full:
            continue
        panels=[cv.imread(str(out/t/'review'/(r['id']+'.jpg'))) for r in per[:4]]
        save(out/t/'worst.jpg',np.vstack(panels))
        for scene in sorted({r['scene'] for r in data}):
            group=[r for r in data if r['scene']==scene]
            groups.append(dict(scene=scene,**metrics(t,group)))
        parent,change,reason=TRIALS[t]
        logs.append(dict(trial=t,parent=parent,reason=reason,change=change,
                         parameters=parameters(t,cfg,base),commit=info['base_commit'],
                         split_version=info['split_sha256'],dev_iou=summary['mean_iou'],
                         dev_dice=summary['mean_dice'],precision=summary['precision'],
                         recall=summary['recall'],examples=' '.join(r['id'] for r in per[:4]),
                         decision='pending review',reason_for_decision=''))
    write_csv(out/'summary.csv',summaries)
    if full:
        write_csv(out/'trial_log.csv',logs)
        write_csv(out/'scenes.csv',groups)
        if info['reference_sha256']!=PREVIOUS_REF:
            print('WARNING: dev references differ from Phase 4. Re-run Phase 4 before comparing.')
        elif 'T08' in results:
            baseline=next(s for s in summaries if s['trial']=='T08')
            if abs(baseline['mean_iou']-.462967)>.0001:
                print('WARNING: check T08 against previous code and parameters.')
    (out/'run.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    # Share only reports and hard examples. No complete dataset or model weights.
    if full:
        import zipfile
        archive=out/'Nosh-Phase5-Results.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for path in sorted(out.rglob('*')):
                if path.is_file() and (path.suffix in ('.csv','.json') or path.name=='worst.jpg'):
                    z.write(path,path.relative_to(out).as_posix())
        print('Results ZIP:',archive)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',help='single development ID')
    parser.add_argument('--trial',choices=TRIALS,nargs='+',help='default: all trials')
    parser.add_argument('--show',action='store_true')
    args=parser.parse_args()
    if args.show and not args.image:
        parser.error('--show requires --image')
    methods=list(dict.fromkeys(args.trial or TRIALS))
    rows=choose(dataset(),args.image)
    split=ROOT/'metadata/splits.csv'
    if digest(split)!=PREVIOUS_SPLIT:
        # Generated text files can acquire CRLF on Windows.
        if hashlib.sha256(split.read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=PREVIOUS_SPLIT:
            raise ValueError('Unexpected split. Check original Phase 1 metadata.')
    cfg=json.loads(CONFIG.read_text(encoding='utf-8-sig'))
    base=json.loads(BASE.read_text(encoding='utf-8-sig'))
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    mode='preview' if args.image else 'runs'
    out=ROOT/'outputs/phase5'/mode/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    print('Output:',out,flush=True)
    files=[CONFIG,BASE,split]+[ROOT/'src'/s for s in ('advanced.py','phase5.py','classical.py','phase4.py')]
    for path in files:
        shutil.copyfile(path,out/path.name)
    results={t:[] for t in methods}
    refhash=hashlib.sha256()
    for i,row in enumerate(rows,1):
        key=row['id']
        im=photo(row)
        # Prediction is independent of mask quality, prompts and ground truth.
        preds={}
        for t in methods:
            start=perf_counter()
            pred,route=predict(im,t,base,cfg)
            ms=(perf_counter()-start)*1000
            if pred.dtype!=np.uint8 or pred.shape!=im.shape[:2] or not np.all((pred==0)|(pred==255)):
                raise ValueError('Invalid output '+t+' '+key)
            preds[t]=(pred,route,ms)
            save(out/t/'masks'/(key+'.png'),pred)
        if record(row,True).exists() or not record(row).exists():
            raise ValueError('Incomplete reference '+key)
        doc=load(row)
        verify(row,doc)
        truth=union(doc['eggs']).astype(np.uint8)*255
        refhash.update(key.encode()+truth.tobytes())
        for t,(pred,route,ms) in preds.items():
            stats=score(truth,pred)
            results[t].append(dict(id=key,scene=row['scene'],route=route,ms=round(ms,4),**stats))
            view=visual(im,truth,pred,key,t,stats['iou'])
            save(out/t/'review'/(key+'.jpg'),view)
            if args.show:
                cv.imshow('Development preview | press any key',view)
                cv.waitKey(0)
                cv.destroyAllWindows()
        print(f'{i}/{len(rows)}  {key}',flush=True)
    info=dict(base_commit=revision(),opencv=cv.__version__,numpy=np.__version__,
              split_sha256=digest(split),reference_sha256=refhash.hexdigest(),
              hashes={f.name:digest(f) for f in files},method_order=methods,mode=mode)
    finalise(out,results,rows,info,cfg,base)
    print('Completed:',out)


if __name__=='__main__':
    main()
