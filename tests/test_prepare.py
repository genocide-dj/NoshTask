import csv
import tempfile
import unittest
from pathlib import Path
from src.prepare import ROOT, save, validate


class PreparationTests(unittest.TestCase):
    def setUp(self):
        with (ROOT/'metadata/groups.csv').open() as stream:
            self.rows = list(csv.DictReader(stream))

    def test_plan(self):
        self.assertEqual(validate(self.rows), 19)

    def test_duplicate(self):
        self.rows[1]['sha256'] = self.rows[0]['sha256']
        with self.assertRaises(ValueError):
            validate(self.rows)

    def test_scene_leak(self):
        dev = next(r for r in self.rows if r['split'] == 'dev')
        dev['scene'] = next(r['scene'] for r in self.rows if r['split'] == 'eval')
        with self.assertRaises(ValueError):
            validate(self.rows)

    def test_missing_image(self):
        with self.assertRaises(ValueError):
            validate(self.rows[:-1])

    def test_safe_rerun(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'example'
            save(path, b'first')
            save(path, b'first')
            with self.assertRaises(ValueError):
                save(path, b'second')
            self.assertEqual(path.read_bytes(), b'first')
