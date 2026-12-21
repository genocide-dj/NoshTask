import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
from src import reference as ref
from src.annotate import Screen, position


class MockSam:
    def predict(self,box,points):
        m = np.zeros((640,640),bool)
        x,y,w,h = box
        m[y:h,x:w]=True
        return dict(box=box,points=points,png=ref.pack(m))


class ReviewTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        patcher = patch.object(ref,'ROOT',Path(t.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.r = dict(id='egg_001',split='dev',sha256='test')
        self.d = ref.state(self.r)
        self.im = np.zeros((640,640,3),np.uint8)
        self.s = Screen(self.r,self.im,MockSam(),self.d,0)
        self.box = [20,30,60,90]

    def add(self):
        self.s.change('box',self.box)
        self.s.change('a')

    def test_click_mapping(self):
        self.assertEqual(position(240,299),(320,320))
        self.assertIsNone(position(480,299))

    def test_draft(self):
        self.add()
        self.s.change('box',[100,110,130,150])
        self.assertEqual(ref.load(self.r,True), self.d)
        self.assertFalse(ref.record(self.r).exists())

    def test_point_undo(self):
        self.s.change('box',self.box)
        self.s.change('point',[25,50,1])
        self.s.change('point',[100,110,0])
        self.s.change('u')
        self.assertEqual(self.d['pending']['points'],[[25,50,1]])

    def test_unaccepted(self):
        self.s.change('box',self.box)
        with self.assertRaises(ValueError):
            ref.approve(self.r,self.d,self.im)

    def test_empty(self):
        with self.assertRaises(ValueError):
            ref.approve(self.r,self.d,self.im)
        ref.approve(self.r,self.d,self.im,True)
        ref.verify(self.r,ref.load(self.r))
        self.assertEqual(self.d['status'],'confirmed_empty')

    def test_duplicate(self):
        self.add()
        with self.assertRaises(ValueError):
            self.add()

    def test_two_eggs(self):
        self.add()
        self.s.change('box',[100,110,130,150])
        self.s.change('a')
        ref.approve(self.r,self.d,self.im)
        ref.verify(self.r,ref.load(self.r))
        self.assertFalse(ref.record(self.r,True).exists())
        self.assertEqual(cv.countNonZero(cv.imread(str(ref.targets(self.r)[0]),0)),3600)

    def test_repair(self):
        self.add()
        ref.approve(self.r,self.d,self.im)
        ref.targets(self.r)[0].write_bytes(b'broken')
        with self.assertRaises(ValueError):
            ref.verify(self.r,self.d)
        ref.export(self.r,ref.load(self.r),self.im)
        ref.verify(self.r,self.d)

    def test_reopen(self):
        self.add()
        ref.approve(self.r,self.d,self.im)
        self.s.change('u')
        self.s.change('r')
        self.assertEqual(len(ref.load(self.r)['eggs']),1)
        ref.approve(self.r,self.d,self.im,True)
        ref.verify(self.r,self.d)
