"""Video adapter for the frozen T13 mask and short-term multi-object tracker."""
from collections import deque
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from .advanced import predict, watershed

ROOT = Path(__file__).resolve().parents[1]


class Detector:
    def __init__(self, mode='t13', diameter=0):
        self.mode = mode
        self.diameter = diameter  # geometric mean width/height, original video pixels
        self.base, self.cfg = [
            json.loads((ROOT / f'configs/phase{n}.json').read_text(encoding='utf-8-sig'))
            for n in (4, 5)]

    def detect(self, frame, rect):
        left, top, width, height = rect
        crop = frame[top:top+height, left:left+width]
        scale = min(1., 640 / max(width, height))
        im = cv.resize(crop, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        if self.mode == 't13':
            mask, route = predict(im, 'T13', self.base, self.cfg)
        else:
            # Optional baseline for light shells on a darker surface.
            hsv = cv.cvtColor(cv.GaussianBlur(im, (5,5), 0), cv.COLOR_BGR2HSV)
            mask = cv.inRange(hsv, (0,0,140), (179,85,255))
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5,5))
            mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
            mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
            route = 'bright'
        shortest = min(im.shape[:2])
        d = self.diameter * scale
        minimum = .52*d if d else max(12, .055*shortest)
        maximum = 1.65*d if d else .94*shortest
        settings = dict(self.cfg['watershed'], min_area_fraction=.32*minimum**2/mask.size,
                        min_radius=max(4, int(minimum*.27)),
                        gap_px=max(11, int(.56*d if d else .085*shortest)))
        # Suppress multiple peaks along one elongated shell.
        labels = watershed(im, mask, settings)
        boxes = []
        for k in np.unique(labels):
            if k == 0:
                continue
            part = (labels == k).astype(np.uint8)
            cnt = max(cv.findContours(part, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0],
                      key=cv.contourArea)
            x,y,w,h = cv.boundingRect(cnt)
            area = cv.contourArea(cnt)
            if not minimum <= (w*h)**.5 <= maximum:
                continue
            if min(w,h)/max(w,h) < .46 or not .48 <= area/(w*h) <= .937:
                continue
            if area < .75*cv.contourArea(cv.convexHull(cnt)):
                continue
            boxes.append([left+(x+w/2)/scale, top+(y+h/2)/scale, w/scale, h/scale])
        return sorted(boxes), mask, route


class Track:
    def __init__(self, key, box):
        self.key = key
        self.size = np.array(box[2:], dtype=float)
        self.pos = np.array(box[:2], dtype=float)
        self.path = deque(maxlen=24)
        self.path.append(tuple(self.pos.astype(int)))
        self.hits, self.missed = 1, 0
        self.kf = cv.KalmanFilter(4,2)
        self.kf.transitionMatrix = np.array([[1,0,1,0],[0,1,0,1],
                                             [0,0,1,0],[0,0,0,1]], np.float32)
        self.kf.measurementMatrix = np.eye(2,4,dtype=np.float32)
        unit = max(1., .025*np.mean(self.size))**2
        self.kf.processNoiseCov = np.diag([.35,.35,.8,.8]).astype('f')*float(unit)
        self.kf.measurementNoiseCov = np.eye(2, dtype='f')*float(unit)
        self.kf.errorCovPost = np.diag([2,2,36,36]).astype('f')*float(unit)
        self.kf.statePost = np.array([*self.pos,0,0],np.float32).reshape(4,1)

    def advance(self):
        self.pos = self.kf.predict()[:2,0].copy()
        self.missed += 1

    def correct(self, box):
        self.pos = self.kf.correct(np.array(box[:2],np.float32).reshape(2,1))[:2,0].copy()
        self.size = .35*self.size + .65*np.array(box[2:])
        self.hits += 1
        self.missed = 0
        self.path.append(tuple(self.pos.astype(int)))

    def cost(self, box):
        # Scale is insensitive to a spinning egg swapping width and height.
        d = np.sqrt(self.size.prod())
        ratio = np.sqrt(box[2]*box[3])/d
        dist = np.linalg.norm(self.pos-box[:2])/max(d,1)
        gate = min(1.8, .78 + .14*self.missed)
        if not .55 <= ratio <= 1.8 or dist > gate:
            return 1e5
        return dist/gate + .35*abs(np.log(ratio)) + .025*self.missed


class Tracker:
    def __init__(self, max_gap=8, min_hits=2):
        self.max_gap, self.min_hits = max_gap, min_hits
        self.next_id = 1
        self.active = []
        self.confirmed = set()

    def reset(self):
        self.active.clear()  # never recycle an ID after a cut

    def step(self, boxes):
        for tr in self.active:
            tr.advance()
        used = set()
        if self.active and boxes:
            costs = np.array([[t.cost(b) for b in boxes] for t in self.active])
            # A dummy column per track permits unmatched predictions.
            matrix = np.hstack((costs, np.full((len(costs),len(costs)),1.25)))
            for i,j in zip(*linear_sum_assignment(matrix)):
                if j < len(boxes) and costs[i,j] < 1.25:
                    self.active[i].correct(boxes[j])
                    used.add(j)
        self.active = [t for t in self.active if
                       t.missed <= self.max_gap and (t.hits >= self.min_hits or not t.missed)]
        for j,b in enumerate(boxes):
            if j not in used:
                self.active.append(Track(self.next_id,b))
                self.next_id += 1
        tracks = [t for t in self.active if t.hits >= self.min_hits]
        self.confirmed.update(t.key for t in tracks)
        return tracks
