"""Two-egg video adaptation for the Mocomi tabletop experiment."""
import argparse
import csv
import hashlib
import json
import zipfile
from datetime import datetime
from pathlib import Path
from time import perf_counter
import numpy as np
import cv2 as cv
from scipy.optimize import linear_sum_assignment
from .egg_tracking import Detector, ROOT
from .phase7 import URL, capture, tile, sheet

SIZE = (480,270)
COLOURS = [(110,245,70),(255,210,35)]


def shells(im):
    # Bright white foreground on the dark table. Reject reflections, shirt and text.
    m = cv.inRange(im,(178,178,178),(255,255,255))
    m = cv.morphologyEx(m,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7)))
    stats = cv.connectedComponentsWithStats(m)[2][1:]
    boxes = []
    for x,y,w,h,area in stats.astype(int):
        if y+h/2 <= 112 or not (1350 < area < 4200):
            continue
        if 38 < w <= 86 and 35 < h <= 80 and .48 < area/(w*h) < .95:
            boxes.append([x+w/2,y+h/2,w,h])
    return np.asarray(sorted(boxes),float).reshape(-1,4)


def move(old,new,p):
    # Robust displacement of a grid over the shell or the hand holding it.
    pts = np.float32([(p[0]+i,p[1]+j) for i in range(-24,25,5)
                      for j in range(-24,25,5) if i*i+j*j<625])
    q,status,err = cv.calcOpticalFlowPyrLK(old,new,pts,None,winSize=(23,23),maxLevel=3)
    ok = status.ravel()>0
    if ok.sum()<10:
        return p.copy()
    delta = np.median((q-pts)[ok],axis=0)
    return np.clip(p+delta,[0,0],[479,269])


def seed(im, boxes, detector):
    # Both T13 and the video-specific detector must agree on two starting positions.
    proposals,_,route = detector.detect(im,(0,0,*SIZE))
    if len(proposals)<2:
        return False
    cost = np.linalg.norm(boxes[:,None,:2]-np.array(proposals)[None,:,:2],axis=2)
    ii,jj = linear_sum_assignment(cost)
    return bool(len(ii)==2 and cost[ii,jj].max()<22)


def locate(frames, detector, fps):
    # One continuous experiment with two eggs. No frame-index or time lookup.
    found = [shells(im) for im in frames]
    pairs = [i for i,b in enumerate(found) if len(b)==2]
    if not pairs:
        raise ValueError('No pair found. Check that the source is the assigned clip.')
    start = next((i for i in pairs[:12] if seed(frames[i],found[i],detector)),None)
    if start is None:
        raise ValueError('No T13-confirmed initial pair')
    stop = max(i for i,b in enumerate(found) if len(b))
    pos = found[start][:,:2].copy()
    size = found[start][:,2:].copy()
    misses = np.zeros(2,int)
    history = {}
    previous = None
    for i in range(start,stop+1):
        grey = cv.cvtColor(frames[i],cv.COLOR_BGR2GRAY)
        est = pos.copy() if previous is None else np.array([move(previous,grey,p) for p in pos])
        previous = grey
        # Prevent a moving hand from dragging a hidden egg into its neighbour.
        if np.linalg.norm(est[0]-est[1]) < 59:
            est = pos.copy()
        boxes = found[i]
        matched = {}
        if len(boxes):
            dist = np.linalg.norm(est[:,None,:]-boxes[None,:,:2],axis=2)
            rr,cc = linear_sum_assignment(dist)
            for r,j in zip(rr,cc):
                if dist[r,j] < 55:
                    matched[r]=j
        for k in range(2):
            if k in matched:
                b=boxes[matched[k]]
                pos[k]=b[:2]
                size[k]=b[2:]
                misses[k]=0
            else:
                pos[k]=est[k]
                misses[k]+=1
                size[k]=[64,56]
        history[i]=(pos.copy(),size.copy(),misses.copy())
    # Backward optical flow limits drift. Ignore it where the two passes disagree.
    for k in range(2):
        back=None
        for i in reversed(history):
            p,wh,gaps=history[i]
            grey=cv.cvtColor(frames[i],cv.COLOR_BGR2GRAY)
            if gaps[k]==0:
                back=p[k].copy()
                end=i
            elif back is not None:
                back=move(later,grey,back)
                if np.linalg.norm(back-p[k])<54:
                    weight=gaps[k]/(gaps[k]+end-i)
                    candidate=(1-weight)*p[k]+weight*back
                    if np.linalg.norm(candidate-p[1-k])>52:
                        p[k]=candidate
            later=grey
    # Bound horizontal drift using the measured range on this fixed table.
    visible = [p[k,0] for p,_,gap in history.values() for k in range(2) if gap[k]==0]
    lo,hi = min(visible),max(visible)
    for k in range(2):
        end = max(i for i,(_,_,gap) in history.items() if gap[k]==0)
        for i,(p,_,gap) in history.items():
            if gap[k]:
                p[k,0]=np.clip(p[k,0],lo,hi)
                if i>end:
                    # No future measurement to constrain a prediction during the cut.
                    p[k]=history[end][0][k]
    return history


def paint(im,box,key,estimated):
    h,w=im.shape[:2]
    cx,cy,a,b = np.rint(box*np.array([w/480,h/270,w/480,h/270])).astype(int)
    colour=COLOURS[key]
    x,y=cx-a//2-5,cy-b//2-5
    x2,y2=cx+a//2+5,cy+b//2+5
    if estimated:
        for xx in range(x,x2,22):
            for yy in (y,y2):
                cv.line(im,(xx,yy),(min(xx+12,x2),yy),colour,3,cv.LINE_AA)
        for yy in range(y,y2,22):
            for xx in (x,x2):
                cv.line(im,(xx,yy),(xx,min(yy+12,y2)),colour,3,cv.LINE_AA)
    else:
        cv.rectangle(im,(x,y),(x2,y2),colour,4,cv.LINE_AA)
    text=f'E{key+1}'+('  EST' if estimated else '')
    width=cv.getTextSize(text,0,.89,2)[0][0]+24
    tx=max(0,min(w-width,cx-width//2))
    ty=max(40,min(y,h-2))
    cv.rectangle(im,(tx,ty-40),(tx+width,ty),(28,26,20),-1)
    cv.putText(im,text,(tx+12,ty-10),0,.89,colour,2,cv.LINE_AA)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--video',type=Path,default=Path('data/video/nosh.mp4'))
    args=ap.parse_args()
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    start_time=perf_counter()
    out=ROOT/'outputs/phase7/spin'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    print('Output',out,flush=True)
    cap=capture(args.video)
    fps=cap.get(cv.CAP_PROP_FPS)
    w,h=[int(cap.get(k)) for k in (3,4)]
    if fps<=0 or abs(w/h-16/9)>.01:
        raise ValueError('Expected a 16:9 clip with valid FPS')
    frames=[]
    while True:
        ok,im=cap.read()
        if not ok:
            break
        frames.append(cv.resize(im,SIZE,interpolation=cv.INTER_AREA))
    cap.release()
    print('Decoded',len(frames),'frames at',fps,'FPS',flush=True)
    history=locate(frames,Detector(),fps)
    original_count=len(frames)
    del frames
    cap=capture(args.video)
    path=out/'tracked.mp4'
    writer=cv.VideoWriter(str(path),cv.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened():
        raise IOError('Cannot create MP4')
    first,last=min(history),max(history)
    samples=set(np.linspace(first,last,12,dtype=int))
    tiles=[]
    n=0
    observed=[0,0]
    with (out/'tracks.csv').open('w',newline='') as f:
        log=csv.writer(f)
        log.writerow(['frame','seconds','id','state','cx','cy','width','height','gap_frames'])
        while True:
            ok,im=cap.read()
            if not ok:
                break
            if n in history:
                pos,size,gaps=history[n]
                for k in range(2):
                    if gaps[k]>5*fps:
                        continue
                    box=np.r_[pos[k],size[k]]
                    paint(im,box,k,gaps[k]>0)
                    if gaps[k]==0:
                        observed[k]+=1
                    log.writerow([n,round(n/fps,4),f'E{k+1}','estimated' if gaps[k] else 'observed',
                                  *np.round(box*[w/480,h/270,w/480,h/270],2),gaps[k]])
                if n in samples:
                    tiles.append(tile(im,f'{n/fps:.2f}s   frame {n}'))
            writer.write(im)
            n+=1
            if n%240==0:
                print('Rendered',n,flush=True)
    cap.release()
    writer.release()
    check=capture(path)
    decoded=0
    while check.grab():
        decoded+=1
    check.release()
    if decoded!=n or n<=last or n!=original_count:
        raise IOError('Output length check failed')
    sheet(out/'overview.jpg',tiles)
    info=dict(source=URL,source_sha256=hashlib.sha256(args.video.read_bytes()).hexdigest(),
              frames=n,output_frames=decoded,width=w,height=h,fps=fps,first=first,last=last,
              tracked_interval=len(history),observed=observed,
              estimated=[sum(0<v[2][k]<=5*fps for v in history.values()) for k in range(2)],
              longest_gap=[int(max(v[2][k] for v in history.values())) for k in range(2)],
              elapsed_seconds=round(perf_counter()-start_time,2))
    info['estimated']=list(map(int,info['estimated']))
    (out/'run.json').write_text(json.dumps(info,indent=2))
    with zipfile.ZipFile(out/'Nosh-Spin-Results.zip','w',8) as z:
        for file in ('run.json','tracks.csv','overview.jpg'):
            z.write(out/file,file)
    print(info)
    print(path)


if __name__=='__main__':
    main()
