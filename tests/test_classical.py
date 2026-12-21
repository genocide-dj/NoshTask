import json
import unittest
import cv2 as cv
import numpy as np
from src.classical import segment, TRIALS
from src.phase4 import score, choose, summary, CONFIG


class ClassicalTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads(CONFIG.read_text())
        self.im=np.zeros((200,200,3),np.uint8)
        cv.ellipse(self.im,(100,100),(50,32),25,0,360,(220,220,220),-1)

    def test_ellipse(self):
        for t in TRIALS:
            m=segment(self.im,t,self.cfg)
            self.assertEqual(m.dtype,np.uint8)
            self.assertEqual(m.shape,(200,200))
            self.assertEqual(set(np.unique(m)),{0,255},t)
            self.assertEqual(m[100,100],255,t)

    def test_black(self):
        for t in TRIALS:
            self.assertFalse(segment(self.im*0,t,self.cfg).any(),t)

    def test_input(self):
        for x in [None,self.im[:,:,0],self.im.astype(float)]:
            with self.assertRaises(ValueError):
                segment(x,'T01',self.cfg)

    def test_input_unchanged(self):
        old=self.im.copy()
        for t in TRIALS:
            segment(self.im,t,self.cfg)
        np.testing.assert_array_equal(self.im,old)

    def test_hsv(self):
        self.im[:]=(0,0,255)
        self.assertFalse(segment(self.im,'T01',self.cfg).any())

    def test_disagreement(self):
        result=score(np.array([1,1,0]),np.array([1,0,1]))
        self.assertEqual(result['iou'],1/3)
        self.assertEqual(result['dice'],.5)

    def test_empty(self):
        a=np.zeros((8,8),np.uint8)
        self.assertEqual(score(a,a)['iou'],1)
        self.assertEqual(score(a,a+1)['dice'],0)
        with self.assertRaises(ValueError):
            score(a,a[1:])

    def test_eval_is_locked(self):
        rows=[dict(id=str(i),split='dev') for i in range(88)]
        rows.append(dict(id='hidden',split='eval'))
        with self.assertRaises(ValueError):
            choose(rows,'hidden')
        self.assertEqual(len(choose(rows)),88)

    def test_average(self):
        a=np.zeros(10)
        s=summary('T00',[dict(ms=1,**score(a,a)),dict(ms=3,**score(a+1,a))])
        self.assertEqual(s['mean_iou'],.5)
        self.assertEqual(s['precision'],'')
        self.assertEqual(s['recall'],0)

    def test_preview_pipeline(self):
        import tempfile
        import shutil
        import contextlib
        import io
        from unittest.mock import patch
        from pathlib import Path
        from src import reference as ref, phase4 as run
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'src').mkdir()
            (root/'metadata').mkdir()
            shutil.copy(run.ROOT/'src/classical.py',root/'src/classical.py')
            (root/'metadata/splits.csv').write_text('fixture')
            rows=[dict(id=str(i),split='dev',sha256='mock',scene='test') for i in range(88)]
            im=np.zeros((640,640,3),np.uint8)
            im[10:200,10:200]=255
            with patch.object(ref,'ROOT',root),patch.object(run,'ROOT',root),patch.object(run,'dataset',return_value=rows),patch.object(run,'photo',return_value=im),patch('sys.argv',['phase4','--image','0','--trial','T00']):
                doc=ref.state(rows[0])
                doc['eggs']=[dict(png=ref.pack(im[:,:,0]>0))]
                ref.approve(rows[0],doc,im)
                with contextlib.redirect_stdout(io.StringIO()):
                    run.main()
                self.assertEqual(len(list(root.rglob('summary.csv'))),1)
