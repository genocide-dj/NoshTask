"""SAM prompts, durable drafts and lossless reference exports for NoshTask."""
import base64
import csv
import json
import os
from datetime import datetime, timezone
from time import perf_counter

import cv2 as cv
import numpy as np
from .sam_preview import ROOT, CHECKPOINT, EXPECTED, digest
from .prepare import validate


def dataset():
    def read(name):
        with (ROOT/'metadata'/name).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    rows = read('manifest.csv')
    validate(rows)
    if read('splits.csv') != [{k:r[k] for k in ('id','scene','split')} for r in rows]:
        raise ValueError('Manifest and split table disagree. Check Phase 1.')
    return rows


def photo(row):
    path = ROOT/row['path']
    if digest(path) != row['sha256']:
        raise ValueError('Input changed: ' + row['id'])
    im = cv.imread(str(path))
    if im is None or im.shape != (640,640,3):
        raise ValueError('Invalid input: ' + row['id'])
    return im


class Engine:
    def __init__(self, device):
        import torch
        import torchvision
        from segment_anything import SamPredictor, sam_model_registry
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. Retry with --device cpu.')
        if not CHECKPOINT.is_file() or digest(CHECKPOINT) != EXPECTED:
            raise ValueError('Check Phase 2 ViT-B checkpoint.')
        self.device = device
        self.torch = torch
        self.versions = [str(torch.__version__), str(torchvision.__version__)]
        model = sam_model_registry['vit_b'](checkpoint=str(CHECKPOINT))
        self.predictor = SamPredictor(model.to(device).eval())

    def sync(self):
        if self.device == 'cuda':
            self.torch.cuda.synchronize()

    def start(self, im):
        self.sync()
        t = perf_counter()
        with self.torch.inference_mode():
            self.predictor.set_image(cv.cvtColor(im, cv.COLOR_BGR2RGB))
        self.sync()
        self.encode_ms = round(1000*(perf_counter()-t), 2)

    def predict(self, box, points):
        # Each correction reuses the same image features and all previous clicks.
        coords = np.array([p[:2] for p in points], np.float32) if points else None
        labels = np.array([p[2] for p in points], np.int32) if points else None
        self.sync()
        t = perf_counter()
        with self.torch.inference_mode():
            masks, scores, _ = self.predictor.predict(
                point_coords=coords, point_labels=labels,
                box=np.asarray(box, np.float32), multimask_output=False)
        self.sync()
        return dict(box=list(box), points=list(points), device=self.device,
                    torch_vision=self.versions, encode_ms=self.encode_ms,
                    decode_ms=round(1000*(perf_counter()-t),2),
                    sam_quality=float(scores[0]), png=pack(masks[0]))


def png(mask):
    ok, buf = cv.imencode('.png', mask.astype(np.uint8)*255)
    if not ok:
        raise OSError('PNG encoding failed')
    return buf.tobytes()


def pack(mask):
    return base64.b64encode(png(mask)).decode('ascii')


def unpack(item):
    raw = np.frombuffer(base64.b64decode(item['png']), np.uint8)
    m = cv.imdecode(raw, cv.IMREAD_UNCHANGED)
    if m is None or m.shape != (640,640) or m.dtype != np.uint8 or not np.all((m==0)|(m==255)):
        raise ValueError('Bad mask format')
    return m > 0


def union(items):
    result = np.zeros((640,640), bool)
    for a in items:
        m = unpack(a)
        if not m.any() or m.all():
            raise ValueError('Empty or full-frame instance')
        if (m & result).sum() >= .85*m.sum():
            raise ValueError('Likely duplicate egg. Check overlap.')
        result |= m
    return result


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes(data)
    os.replace(tmp, path)


def record(row, draft=False):
    folder = 'reference_drafts' if draft else 'reference_records'
    return ROOT/'data'/folder/(row['id']+'.json')


def state(row):
    return dict(id=row['id'], split=row['split'], source_sha256=row['sha256'],
                checkpoint=EXPECTED, model='vit_b', eggs=[], pending=None, history=[])


def load(row, draft=False):
    doc = json.loads(record(row,draft).read_text(encoding='utf8'))
    base = state(row)
    for k in ('id','split','source_sha256','checkpoint','model'):
        if doc[k] != base[k]:
            raise ValueError('Mismatched reference: '+row['id'])
    if not draft:
        if doc['pending'] or doc['status'] != ('approved' if doc['eggs'] else 'confirmed_empty'):
            raise ValueError('Invalid approval')
    return doc


def note(doc, action):
    doc['history'].append(dict(action=action, time=datetime.now(timezone.utc).isoformat()))


def draft(row, doc, action):
    note(doc, action)
    doc['status'] = 'draft'
    write(record(row,True), json.dumps(doc,indent=2).encode())


def targets(row):
    key = row['id']
    return (ROOT/'data/reference_masks'/(key+'.png'),
            ROOT/'data/reference_instances'/key,
            ROOT/'outputs/sam/review'/(key+'.jpg'))


def export(row, doc, im):
    mask, folder, overlay = targets(row)
    merged = union(doc['eggs'])
    folder.mkdir(parents=True, exist_ok=True)
    for i, egg in enumerate(doc['eggs'],1):
        write(folder/f'{i:03}.png', png(unpack(egg)))
    for path in folder.glob('[0-9][0-9][0-9].png'):
        if int(path.stem) > len(doc['eggs']):
            path.unlink()
    write(mask, png(merged))
    out = im.copy()
    out[merged] = .5*out[merged]+[10,15,120]
    write(overlay, cv.imencode('.jpg',out)[1].tobytes())


def approve(row, doc, im, empty=False):
    if doc['pending'] is not None or bool(doc['eggs']) == empty:
        raise ValueError('Press A for the red egg first. If no egg is visible, use E twice.')
    union(doc['eggs'])
    status = 'confirmed_empty' if empty else 'approved'
    draft(row,doc,'save '+status)
    doc['status'] = status
    export(row,doc,im)
    write(record(row),json.dumps(doc,indent=2).encode())
    record(row,True).unlink(missing_ok=True)


def verify(row, doc):
    path, folder, overlay = targets(row)
    def check(p, m):
        if not p.is_file() or not np.array_equal(cv.imread(str(p),-1),m.astype(np.uint8)*255):
            raise ValueError('Missing or different mask: '+str(p))
    check(path, union(doc['eggs']))
    if not overlay.is_file() or len(list(folder.glob('*.png'))) != len(doc['eggs']):
        raise ValueError('Check overlay and instance count')
    for i, egg in enumerate(doc['eggs'],1):
        check(folder/f'{i:03}.png',unpack(egg))
