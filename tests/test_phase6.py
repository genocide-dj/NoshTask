import unittest
import numpy as np
from src.phase6 import partition, validate_prediction, describe, score


def fixture():
    return [dict(id=str(i), sha256=str(i), split='dev' if i<88 else 'eval',
                 scene='a' if i<88 else 'b') for i in range(110)]


class Phase6Tests(unittest.TestCase):
    def test_split(self):
        self.assertEqual(list(map(len,partition(fixture()))),[88,22])

    def test_overlap(self):
        for k in ['scene','sha256','id']:
            rows = fixture()
            rows[-1][k] = rows[0][k]
            with self.assertRaises(ValueError):
                partition(rows)

    def test_missing(self):
        with self.assertRaises(ValueError):
            partition(fixture()[:-1])

    def test_mask(self):
        validate_prediction(np.array([[0,255]], dtype=np.uint8), (1,2))
        for a in [np.ones((1,2),np.uint8), np.zeros((1,2)), np.zeros((2,2),np.uint8)]:
            with self.assertRaises(ValueError):
                validate_prediction(a, (1,2))

    def test_overlap_math(self):
        r = score(np.array([1,1,0]), np.array([0,1,1]))
        self.assertEqual(r['iou'],1/3)
        self.assertEqual(r['dice'],.5)

    def test_failures(self):
        self.assertEqual(describe(dict(tp=0,fp=1,fn=2)), 'No overlap')
        self.assertEqual(describe(dict(tp=0,fp=0,fn=2)), 'Empty prediction')
