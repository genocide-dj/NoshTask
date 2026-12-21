import unittest
import numpy as np
import cv2 as cv

from src.egg_tracking import Detector, Tracker
from src.phase7 import rectangle


def egg(x, y=60):
    return [x,y,40,54]


class TrackingTests(unittest.TestCase):
    def test_confirm(self):
        tr = Tracker()
        self.assertEqual(tr.step([egg(40)]), [])
        self.assertEqual(tr.step([egg(42)])[0].key, 1)

    def test_noise(self):
        tr = Tracker()
        tr.step([egg(40)])
        tr.step([])
        self.assertEqual(tr.step([egg(40)]), [])

    def test_reverse_order(self):
        tr = Tracker(min_hits=1)
        tr.step([egg(40),egg(140)])
        a,b = tr.step([egg(136),egg(44)])
        self.assertEqual((a.key,b.key),(1,2))
        self.assertLess(a.pos[0],b.pos[0])

    def test_crossing(self):
        tr = Tracker(min_hits=1)
        for n in range(15):
            a,b = tr.step(sorted([egg(40+n*8,50),egg(152-n*8,85)]))
        self.assertGreater(a.pos[0],b.pos[0])

    def test_brief_gap(self):
        tr = Tracker(max_gap=2,min_hits=1)
        tr.step([egg(40)])
        self.assertEqual(tr.step([])[0].missed,1)
        self.assertEqual(tr.step([egg(44)])[0].key,1)

    def test_expiry(self):
        tr = Tracker(max_gap=1,min_hits=1)
        tr.step([egg(40)])
        tr.step([])
        self.assertEqual(tr.step([]),[])
        self.assertEqual(tr.step([egg(40)])[0].key,2)

    def test_distant_object(self):
        tr = Tracker(min_hits=1)
        tr.step([egg(40)])
        self.assertEqual([t.key for t in tr.step([egg(400)]) if not t.missed],[2])

    def test_cut(self):
        tr = Tracker(min_hits=1)
        tr.step([egg(40)])
        tr.reset()
        self.assertEqual(tr.step([egg(40)])[0].key,2)

    def test_roi(self):
        with self.assertRaises(ValueError):
            rectangle([30,20,100,100],110,200)

    def test_empty(self):
        im = np.zeros((240,320,3),np.uint8)
        self.assertFalse(Detector('bright').detect(im,(0,0,320,240))[0])

    def test_touching(self):
        im = np.zeros((240,320,3),np.uint8)
        for x in [120,198]:
            cv.circle(im,(x,120),40,(240,240,240),-1)
        boxes,_,_ = Detector('bright',80).detect(im,(0,0,320,240))
        self.assertEqual(len(boxes),2)
