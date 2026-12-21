"""Inspect, preview and track a local copy of the Nosh assignment video."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from time import perf_counter
import zipfile

import cv2 as cv
import numpy as np
from .egg_tracking import Detector, Tracker, ROOT

URL = 'https://www.youtube.com/watch?v=Y4JyV94y2_A'
OUTPUT = ROOT/'outputs/phase7'


def capture(path):
    if not path.is_file():
        raise FileNotFoundError(f'Place a local video at {path}')
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError('Cannot decode input. Try an H.264 MP4 file.')
    return cap


def rectangle(arg,w,h):
    x,y,a,b = arg or (0,0,w,h)
    if min(x,y)<0 or min(a,b)<32 or x+a>w or y+b>h:
        raise ValueError(f'ROI must fit {w} x {h}. Use x y width height.')
    return x,y,a,b


def label(im, text, x, y, colour=(255,255,255), size=.53):
    for c,t in [((15,17,22),4),(colour,1)]:
        cv.putText(im,text,(int(x),int(y)),cv.FONT_HERSHEY_SIMPLEX,size,c,t,cv.LINE_AA)


def tile(im, text):
    out = np.zeros((235,360,3),np.uint8)
    h,w = im.shape[:2]
    s = min(360/w,202/h)
    small = cv.resize(im,(max(1,round(w*s)),max(1,round(h*s))),interpolation=cv.INTER_AREA)
    a,b = small.shape[:2]
    y,x = (202-a)//2,(360-b)//2
    out[y:y+a,x:x+b] = small
    label(out,text,8,224,size=.48)
    return out


def sheet(path,tiles):
    if not tiles:
        raise RuntimeError('No frames to display')
    while len(tiles)%3:
        tiles.append(np.zeros_like(tiles[0]))
    if not cv.imwrite(str(path),np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)])):
        raise OSError(path)


def inspect(cap, total, fps, det, roi, out):
    if total<=0:
        raise ValueError('Video has no frame count. Re-encode to constant FPS MP4.')
    tiles, masks = [], []
    for n in np.unique(np.linspace(0,total-1,min(12,total),dtype=int)):
        cap.set(cv.CAP_PROP_POS_FRAMES,int(n))
        ok,frame = cap.read()
        if not ok:
            print('Seek failed',n)
            continue
        boxes,mask,route = det.detect(frame,roi)
        x,y,w,h = roi
        cv.rectangle(frame,(x,y),(x+w-1,y+h-1),(180,135,40),1)
        for u,v,a,b in boxes:
            cv.rectangle(frame,(int(u-a/2),int(v-b/2)),(int(u+a/2),int(v+b/2)),(30,230,100),2)
        txt = f'{n/fps:.2f}s  frame {n}  {len(boxes)} boxes'
        tiles.append(tile(frame,txt))
        masks.append(tile(cv.cvtColor(mask,cv.COLOR_GRAY2BGR),f'{n/fps:.2f}s  {route}'))
        print(txt,flush=True)
    sheet(out/'samples.jpg',tiles)
    sheet(out/'masks.jpg',masks)


def draw(frame, tracks, n, fps, shot):
    height,width = frame.shape[:2]
    for t in tracks:
        if t.missed>min(4,round(fps*.12)):
            continue
        x,y = map(int,t.pos)
        a,b = (t.size/2).astype(int)
        colour = [(100,240,95),(255,210,45),(70,150,255),(225,110,230)][(t.key-1)%4]
        if t.missed:
            colour=(190,190,190)
        cv.polylines(frame,[np.array(t.path,np.int32)],False,colour,2,cv.LINE_AA)
        cv.rectangle(frame,(x-a,y-b),(x+a,y+b),colour,1 if t.missed else 2)
        label(frame,f'E{t.key}'+(' ?' if t.missed else ''),max(2,min(width-65,x-a)),
              max(20,min(height-5,y-b-6)),colour,.62)
    visible=sum(t.missed==0 for t in tracks)
    label(frame,f'{n/fps:.2f}s  |  shot {shot}  |  observed {visible}',8,height-10)


def track(cap, fps, total, det, roi, out, args, w,h):
    start=round(args.start*fps)
    if start:
        if not cap.set(cv.CAP_PROP_POS_FRAMES,start):
            raise RuntimeError('Seek failed')
    limit=round(args.seconds*fps) if args.seconds else None
    tracker=Tracker(round(args.gap*fps),args.hits)
    previous=None
    count=empty=shot=0
    samples=[]
    recorded=out/'tracked.mp4'
    writer=cv.VideoWriter(str(recorded),cv.VideoWriter_fourcc(*'mp4v'),fps,(w+w%2,h+h%2))
    if not writer.isOpened():
        raise RuntimeError('Cannot open mp4v output writer')
    begin=perf_counter()
    interval=max(1,((limit or total or 120)-start*(limit is None))//12)
    try:
        with (out/'tracks.csv').open('w',newline='') as tf,(out/'frames.csv').open('w',newline='') as ff:
            log,frames=csv.writer(tf),csv.writer(ff)
            log.writerow(['frame','seconds','shot','id','state','cx','cy','width','height','gap_frames'])
            frames.writerow(['frame','seconds','shot','route','detections','observed','predicted','cut_score'])
            while limit is None or count<limit:
                ok,frame=cap.read()
                if not ok:
                    break
                n=start+count
                small=cv.resize(frame,(64,36),interpolation=cv.INTER_AREA)
                change=float(cv.absdiff(previous,small).mean()) if previous is not None else 0.
                if previous is None or change>args.cut:
                    tracker.reset()
                    shot+=1
                previous=small
                boxes,_,route=det.detect(frame,roi)
                tracks=tracker.step(boxes)
                visible=sum(t.missed==0 for t in tracks)
                if not visible:
                    empty+=1
                frames.writerow([n,round(n/fps,5),shot,route,len(boxes),visible,len(tracks)-visible,round(change,2)])
                for t in tracks:
                    log.writerow([n,round(n/fps,5),shot,t.key,'predicted' if t.missed else 'observed',
                                  *[round(float(v),2) for v in (*t.pos,*t.size)],t.missed])
                draw(frame,tracks,n,fps,shot)
                writer.write(cv.copyMakeBorder(frame,0,h%2,0,w%2,cv.BORDER_REPLICATE))
                if count%interval==0 and len(samples)<12:
                    samples.append(tile(frame,f'Frame {n}   observed {visible}'))
                count+=1
                if count==1 or count%30==0:
                    print('Written',count,'frames | source frame',n,'| observed',visible,flush=True)
    finally:
        writer.release()
    elapsed=perf_counter()-begin
    if not count:
        raise ValueError('No frames read. Check --start and source.')
    check=capture(recorded)
    decoded=0
    while check.grab():
        decoded+=1
    check.release()
    if decoded!=count:
        raise IOError(f'Output mismatch: {decoded} / {count}')
    sheet(out/'overview.jpg',samples)
    info=dict(processed=count,output_frames=decoded,shots=shot,confirmed_ids=len(tracker.confirmed),
              frames_without_observations=empty,processing_seconds=round(elapsed,3),
              processing_fps=round(count/elapsed,3))
    if not limit and total and count+start!=total:
        info['warning']='Input frame count differs from metadata. Check end of video.'
    if not tracker.confirmed:
        info['warning']='No confirmed tracks. Review samples before using output.'
    print(info)
    return info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['inspect','track'])
    p.add_argument('--video',type=Path,default=Path('data/video/nosh.mp4'))
    p.add_argument('--mode',choices=['t13','bright'],default='t13')
    p.add_argument('--roi',type=int,nargs=4,metavar=('X','Y','W','H'))
    p.add_argument('--diameter',type=int,default=0)
    p.add_argument('--start',type=float,default=0)
    p.add_argument('--seconds',type=float,default=0)
    p.add_argument('--gap',type=float,default=.3)
    p.add_argument('--hits',type=int,default=2)
    p.add_argument('--cut',type=float,default=48)
    a=p.parse_args()
    if min(a.start,a.seconds,a.gap,a.diameter)<0 or a.hits<1 or a.cut<=0:
        p.error('Invalid time, diameter, hits or cut threshold')
    cv.ocl.setUseOpenCL(False)
    cv.setNumThreads(1)
    cap=capture(a.video)
    try:
        fps=cap.get(cv.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps<=0:
            raise ValueError('Input FPS unavailable')
        w,h,total=[int(cap.get(k)) for k in (cv.CAP_PROP_FRAME_WIDTH,cv.CAP_PROP_FRAME_HEIGHT,cv.CAP_PROP_FRAME_COUNT)]
        roi=rectangle(a.roi,w,h)
        out=OUTPUT/a.action/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        out.mkdir(parents=True)
        print('Output:',out,flush=True)
        print(w,h,'FPS',fps,'frames',total,'seconds',round(total/fps,2))
        det=Detector(a.mode,a.diameter)
        info=dict(assignment_url=URL,source=a.video.name,width=w,height=h,fps=fps,source_frames=total,
                  options={k:v for k,v in vars(a).items() if k!='video'},opencv=cv.__version__)
        digest=hashlib.sha256()
        with a.video.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):
                digest.update(chunk)
        info['source_sha256']=digest.hexdigest()
        if a.action=='inspect':
            inspect(cap,total,fps,det,roi,out)
        else:
            info.update(track(cap,fps,total,det,roi,out,a,w,h))
        (out/'run.json').write_text(json.dumps(info,indent=2),encoding='utf8')
        archive=out/'Nosh-Phase7-Results.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for file in out.iterdir():
                if file.suffix in ('.csv','.json','.jpg'):
                    z.write(file,file.name)
        print('Review ZIP:',archive)
    finally:
        cap.release()


if __name__=='__main__':
    main()
