import unittest
import numpy as np
import cv2 as cv
from src.spin import shells, move, locate


class Stub:
    def detect(self, im, roi):
        return shells(im).tolist(), None, 'T13'


class SpinTests(unittest.TestCase):
    def scene(self):
        im=np.zeros((270,480,3),np.uint8)
        for x in (100,200):
            cv.ellipse(im,(x,156),(32,25),0,0,360,(245,245,245),-1)
        return im

    def test_table_pair(self):
        self.assertEqual(len(shells(self.scene())),2)

    def test_top_clutter(self):
        a=self.scene()
        cv.circle(a,(260,65),28,(255,255,255),-1)
        self.assertEqual(len(shells(a)),2)

    def test_blank(self):
        with self.assertRaises(ValueError):
            locate([np.zeros_like(self.scene())],Stub(),24)

    def test_gap_recovery(self):
        im=self.scene()
        occluded=im.copy()
        occluded[:,:150]=0
        history=locate([im,occluded,im],Stub(),24)
        self.assertEqual(history[1][2].tolist(),[1,0])
        self.assertEqual(history[2][2].tolist(),[0,0])
        self.assertLess(history[2][0][0,0],history[2][0][1,0])

    def test_motion(self):
        im=cv.cvtColor(self.scene(),cv.COLOR_BGR2GRAY)
        shifted=np.roll(im,5,axis=1)
        p=move(im,shifted,np.array([100.,156.]))
        self.assertAlmostEqual(p[0],105,delta=1)
