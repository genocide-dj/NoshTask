import unittest
import numpy as np
from src.sam_preview import pick_box, render, dev_photo


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((20, 30, 3), np.uint8)

    def test_eval_rejected(self):
        with self.assertRaises(ValueError):
            dev_photo('egg_010')

    def test_box(self):
        for box in [[0,0,0,5], [-1,1,10,10], [1,2,31,20], [1,8,5,2]]:
            with self.assertRaises(ValueError):
                pick_box(self.image, box)

    def test_binary_overlay(self):
        mask = np.zeros((20,30), bool)
        mask[3:6,4:9] = True
        binary, overlay, view = render(self.image, mask, [4,3,9,6])
        self.assertEqual(set(np.unique(binary)), {0,255})
        self.assertEqual(view.shape, (20,90,3))
        self.assertFalse(overlay[~mask].any())
        self.assertFalse(self.image.any())

    def test_empty_mask(self):
        with self.assertRaises(ValueError):
            render(self.image, np.zeros((20,30), bool), [1,1,4,4])
