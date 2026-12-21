"""Review SAM segmentations. Run python -m src.annotate --help."""
import argparse
import csv
from collections import Counter

import cv2 as cv
import numpy as np
from . import reference as ref

NAME = 'Nosh | SAM reference review'
SIZE = 480
TOP = 59


def report(rows, check=False, rebuild=False):
    counts = Counter()
    table = []
    for row in rows:
        n, status = '', 'pending'
        try:
            if ref.record(row, True).exists():
                ref.load(row, True)
                status = 'draft'
            elif ref.record(row).exists():
                doc = ref.load(row)
                if check or rebuild:
                    image = ref.photo(row)
                    if rebuild:
                        ref.export(row, doc, image)
                    ref.verify(row, doc)
                n = len(doc['eggs'])
                status = doc['status']
        except (ValueError, KeyError, OSError, TypeError, cv.error) as e:
            status = 'error'
            print(row['id'],e)
        counts[status] += 1
        table.append([row['id'], row['split'], status, n])
    path = ref.ROOT/'outputs/sam/progress.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('w', newline='', encoding='utf8') as f:
            w = csv.writer(f)
            w.writerow(['id','split','status','instances'])
            w.writerows(table)
    except PermissionError:
        print('Close progress.csv in Excel and run --status again.')
    for split in ('dev','eval'):
        part = [r for r in table if r[1]==split]
        print(split, sum(r[2] in ('approved','confirmed_empty') for r in part), '/',len(part))
    print(dict(counts))
    return counts['approved']+counts['confirmed_empty']


def position(x,y):
    if 0 <= x < SIZE and TOP <= y < TOP+SIZE:
        return (int(x*640/SIZE),int((y-TOP)*640/SIZE))


class Screen:
    def __init__(self, row, image, model, doc, total):
        self.row, self.im, self.model, self.doc = row,image,model,doc
        self.total = total
        self.start = self.last = self.event = None
        self.message = 'Draw a box around ONE egg in the left photo.'
        self.confirm = False

    def mouse(self,event,x,y,flags,param):
        if self.event is not None:
            return
        pos = position(x,y)
        if event == cv.EVENT_LBUTTONDOWN and pos:
            self.start = self.last = pos
        elif event == cv.EVENT_MOUSEMOVE and self.start and pos:
            self.last = pos
        elif event == cv.EVENT_LBUTTONUP and self.start:
            first = self.start
            self.start = self.last = None
            if not pos:
                return
            a,b = sorted([first[0],pos[0]])
            c,d = sorted([first[1],pos[1]])
            if b-a>=6 and d-c>=6:
                self.event = ('box',[a,c,b,d])
            elif max(b-a,d-c)<6:
                self.event = ('point',[*pos,1])
        elif event==cv.EVENT_RBUTTONDOWN and pos:
            self.event = ('point',[*pos,0])

    def change(self, action, value=None):
        self.confirm = False
        d = self.doc
        p = d['pending']
        eggs = d['eggs']
        if action == 'box':
            d['pending'] = self.model.predict(value,[])
        elif action == 'point':
            if not p:
                self.message = 'Draw a box first. One click is not a box.'
                return
            d['pending'] = self.model.predict(p['box'],p['points']+[value])
        elif action == 'u':
            if p and p['points']:
                d['pending'] = self.model.predict(p['box'],p['points'][:-1])
            elif p:
                d['pending'] = None
            elif eggs:
                d['pending'] = eggs.pop()
            else:
                return
        elif action == 'r':
            d['pending'] = None
        elif action == 'a':
            if not p:
                self.message = 'No red candidate. Draw a box first.'
                return
            ref.union(eggs+[p])
            eggs.append(p)
            d['pending'] = None
        else:
            return
        ref.draft(self.row,d,action)
        self.message = ('Check red mask. Left adds, right excludes. A accepts.' if d['pending']
                        else 'Draft saved. Draw another box or press S when all eggs are green.')

    def frame(self):
        d = self.doc
        p = d['pending']
        left = self.im.copy()
        right = np.zeros_like(left)
        for i,egg in enumerate(d['eggs'],1):
            m = ref.unpack(egg)
            left[m] = .55*left[m]+[36,110,25]
            right[m] = 255
            yy,xx = np.where(m)
            cv.putText(left,str(i),(int(xx.mean()),int(yy.mean())),0,1,(0,0,0),3)
        if p:
            m = ref.unpack(p)
            right[m] = 255
            left[m] = .55*left[m]+[15,20,110]
            x,y,x2,y2 = p['box']
            cv.rectangle(left,(x,y),(x2,y2),(0,200,255),2)
            for x,y,v in p['points']:
                cv.circle(left,(x,y),7,(0,0,0),-1)
                cv.circle(left,(x,y),5,(50,255,70) if v else (255,100,50),-1)
        if self.start:
            cv.rectangle(left,self.start,self.last,(0,255,255),2)
        out = np.full((TOP+SIZE+96,SIZE*2,3),(43,33,23),np.uint8)
        out[TOP:TOP+SIZE,:SIZE] = cv.resize(left,(SIZE,SIZE))
        out[TOP:TOP+SIZE,SIZE:] = cv.resize(right,(SIZE,SIZE),interpolation=cv.INTER_NEAREST)
        def text(x,y,s,colour=(245,245,245),size=.53):
            cv.putText(out,safe(s),(x,y),0,size,colour,1,cv.LINE_AA)
        def safe(s):
            return s[:95]
        text(12,23,f"NOSH   /   {self.row['id']}    {self.row['split']}     |     {self.total}/110 reviewed      |     {len(d['eggs'])} accepted",(114,231,196),.61)
        text(12,47,'Drag box here   |   Red candidate, green accepted')
        text(SIZE+12,47,'Combined preview including candidate')
        text(12,565,self.message,(60,205,255))
        text(12,593,'A  Accept egg      U  Undo      R  Reject red      S  Save image      K  Skip      Q  Quit')
        text(12,618,'Left click  Include     Right click  Exclude     E twice  Confirm no visible egg')
        return out

    def run(self):
        cv.namedWindow(NAME,cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(NAME,self.mouse)
        try:
            while True:
                cv.imshow(NAME,self.frame())
                key = cv.waitKey(35)
                if cv.getWindowProperty(NAME,cv.WND_PROP_VISIBLE)<1:
                    return 'q'
                char = chr(key & 255).lower() if key>=0 else ''
                try:
                    if self.event:
                        action,value = self.event
                        self.event = None
                        self.change(action,value)
                        continue
                    if not char:
                        continue
                    if char!='e':
                        self.confirm=False
                    if char in ('q','k',chr(27)):
                        return 'k' if char=='k' else 'q'
                    if char=='s':
                        ref.approve(self.row,self.doc,self.im)
                        return 'saved'
                    if char=='e':
                        if self.doc['eggs'] or self.doc['pending']:
                            self.message='Remove all masks before marking empty.'
                        elif self.confirm:
                            ref.approve(self.row,self.doc,self.im,True)
                            return 'saved'
                        else:
                            self.confirm=True
                            self.message='No visible egg? Press E again to save EMPTY. Otherwise press R.'
                    else:
                        self.change(char)
                except ValueError as exc:
                    self.message = str(exc)
        finally:
            cv.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--split',choices=['dev','eval','all'],default='all')
    p.add_argument('--image',help='Work on just one ID, e.g. egg_114')
    p.add_argument('--edit',action='store_true',help='Reopen an approved --image')
    action = p.add_mutually_exclusive_group()
    for opt in ('status','validate','rebuild'):
        action.add_argument('--'+opt,action='store_true')
    args = p.parse_args()
    rows = ref.dataset()
    total = report(rows,args.validate,args.rebuild)
    if args.validate or args.rebuild:
        if total != len(rows):
            raise SystemExit('Incomplete. Inspect outputs/sam/progress.csv.')
        print('Verified all 110 references.')
        return
    if args.status:
        return
    if args.edit and not args.image:
        p.error('--edit requires --image')
    todo = []
    for r in sorted(rows,key=lambda r:(r['split'],r['id'])):
        if args.split!='all' and r['split']!=args.split:
            continue
        if args.image and r['id']!=args.image:
            continue
        if args.edit or ref.record(r,True).exists() or not ref.record(r).exists():
            todo.append(r)
    if not todo:
        print('No pending images in selection. Check ID or use --image ID --edit.')
        return
    model = ref.Engine(args.device)
    for row in todo:
        print('Encoding',row['id'],flush=True)
        image = ref.photo(row)
        if ref.record(row,True).exists():
            doc = ref.load(row,True)
        elif ref.record(row).exists():
            doc = ref.load(row)
        else:
            doc = ref.state(row)
        model.start(image)
        result = Screen(row,image,model,doc,total).run()
        print(row['id'], result)
        total = report(rows)
        if result=='q':
            break


if __name__=='__main__':
    main()
