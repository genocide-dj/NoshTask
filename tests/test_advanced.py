import json
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from src import advanced as alg
from src.phase5 import CONFIG, BASE, metrics, choose


class Phase5Tests(unittest.TestCase):
    def setUp(self):
        self.base=json.loads(BASE.read_text())
        self.cfg=json.loads(CONFIG.read_text())
        self.blank=np.zeros((200,240,3),np.uint8)
        self.im=self.blank.copy()
        cv.ellipse(self.im,(120,100),(62,42),25,0,360,(220,225,230),-1)

    def test_valid_outputs(self):
        original=self.im.copy()
        for t in alg.TRIALS:
            with self.subTest(t=t):
                m,_=alg.predict(self.im,t,self.base,self.cfg)
                self.assertEqual(m.shape,self.im.shape[:2])
                self.assertEqual(m.dtype,np.uint8)
                self.assertEqual(set(np.unique(m)),{0,255})
                self.assertTrue(m[100,120])
        np.testing.assert_array_equal(original,self.im)

    def test_black(self):
        for t in alg.TRIALS:
            self.assertFalse(alg.predict(self.blank,t,self.base,self.cfg)[0].any(),t)

    def test_eval_locked(self):
        rows=[{'id':str(i),'split':'dev'} for i in range(88)]
        rows.append({'id':'holdout','split':'eval'})
        with self.assertRaises(ValueError):
            choose(rows,'holdout')

    def test_empty_fallback(self):
        blank=self.blank[:,:,0]
        with patch.object(alg,'segment',side_effect=[blank,self.im[:,:,0]]) as model:
            mask,route=alg.predict(self.im,'T08',self.base,self.cfg)
            self.assertEqual(route,'T01')
            self.assertEqual(model.call_count,2)
            self.assertTrue(mask.any())

    def test_nonempty_route(self):
        with patch.object(alg,'segment',return_value=self.im[:,:,0]) as model:
            _,route=alg.predict(self.im,'T08',self.base,self.cfg)
            self.assertEqual(route,'T07')
            self.assertEqual(model.call_count,1)

    def test_watershed(self):
        m=np.zeros((200,240),np.uint8)
        for x in (80,160):
            cv.circle(m,(x,100),45,255,-1)
        lab=alg.watershed(cv.cvtColor(m,cv.COLOR_GRAY2BGR),m,self.cfg['watershed'])
        self.assertEqual(len(np.unique(lab[lab>0])),2)
        self.assertFalse(lab[m==0].any())

    def test_refine_no_background(self):
        m=np.full(self.blank.shape[:2],255,np.uint8)
        np.testing.assert_array_equal(alg.refine(self.blank,m,self.cfg['grabcut']),m)

    def test_repeatability(self):
        a=alg.predict(self.im,'T13',self.base,self.cfg)[0]
        b=alg.predict(self.im,'T13',self.base,self.cfg)[0]
        np.testing.assert_array_equal(a,b)

    def test_method_error(self):
        with self.assertRaises(ValueError):
            alg.predict(self.im,'missing',self.base,self.cfg)

    def test_empty_vs_miss(self):
        rows=[dict(iou=0.,dice=0.,tp=0,fp=i,fn=5,ms=1.) for i in [0,3]]
        result=metrics('T08',rows)
        self.assertEqual(result['empty_predictions'],1)
        self.assertEqual(result['zero_overlap'],2)
