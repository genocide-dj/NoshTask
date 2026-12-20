"""Phase 2. Run one human-supplied box on a development photo only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT/'weights/sam_vit_b_01ec64.pth'
EXPECTED = 'ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def dev_photo(key):
    with (ROOT/'metadata/manifest.csv').open(encoding='utf-8-sig') as f:
        row = next((r for r in csv.DictReader(f) if r['id'] == key), None)
    if not row or row['split'] != 'dev':
        raise ValueError('Choose an existing development ID.')
    path = ROOT/row['path']
    if digest(path) != row['sha256']:
        raise ValueError('Photo differs from Phase 1 manifest.')
    image = cv.imread(str(path))
    if image is None:
        raise ValueError('Cannot read photo.')
    return image


def pick_box(image, supplied):
    if supplied is None:
        x, y, w, h = cv.selectROI('Draw one box then press ENTER', image, False, False)
        cv.destroyAllWindows()
        supplied = (x, y, x+w, y+h)
    left, top, right, bottom = supplied
    h, w = image.shape[:2]
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError('Box is empty or outside the image.')
    return np.asarray(supplied, dtype=np.float32)


def render(image, mask, box):
    if mask.shape != image.shape[:2] or not mask.any() or mask.all():
        raise ValueError('Check the mask dimensions and foreground.')
    binary = mask.astype(np.uint8) * 255
    overlay = image.copy()
    overlay[mask] = 0.45 * image[mask] + 0.55 * np.array([25, 30, 245])
    prompt = image.copy()
    left, top, right, bottom = map(int, box)
    cv.rectangle(prompt, (left, top), (right, bottom), (40, 230, 80), 3)
    view = np.hstack([prompt, cv.cvtColor(binary, cv.COLOR_GRAY2BGR), overlay])
    return binary, overlay, view


def main():
    import torch
    import torchvision
    from segment_anything import SamPredictor, sam_model_registry
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', default='egg_101')
    p.add_argument('--box', nargs=4, type=int, metavar=('X1','Y1','X2','Y2'))
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    p.add_argument('--show', action='store_true')
    args = p.parse_args()
    gpu = args.device == 'cuda'
    if gpu and not torch.cuda.is_available():
        p.error('CUDA unavailable. Check PyTorch or use --device cpu.')
    if not CHECKPOINT.exists() or digest(CHECKPOINT) != EXPECTED:
        p.error('Missing or incorrect official ViT-B checkpoint in weights/')
    image = dev_photo(args.image)
    box = pick_box(image, args.box)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    model = sam_model_registry['vit_b'](checkpoint=str(CHECKPOINT)).to(args.device).eval()
    predictor = SamPredictor(model)
    rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    if gpu:
        torch.cuda.synchronize()
    start = perf_counter()
    with torch.inference_mode():
        predictor.set_image(rgb)
        masks, scores, _ = predictor.predict(box=box, multimask_output=False)
    if gpu:
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    binary, overlay, view = render(image, masks[0], box)
    out = ROOT/'outputs/sam/preview'/args.image
    out.mkdir(parents=True, exist_ok=True)
    for name, im in [('mask.png',binary), ('overlay.jpg',overlay), ('comparison.jpg',view)]:
        if not cv.imwrite(str(out/name), im):
            raise OSError(name)
    info = dict(image=args.image, split='dev', box_xyxy=box.astype(int).tolist(),
                checkpoint_sha256=EXPECTED, model='vit_b', torch=torch.__version__,
                torchvision=torchvision.__version__, device=args.device,
                gpu=torch.cuda.get_device_name(0) if gpu else None,
                peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,1) if gpu else None,
                inference_seconds=round(elapsed,3), sam_predicted_iou=float(scores[0]),
                foreground_pixels=int(masks[0].sum()), status='unreviewed preview')
    report = json.dumps(info, indent=2)
    (out/'run.json').write_text(report, encoding='utf-8')
    print(report, out, sep='\n')
    if args.show:
        cv.imshow('Prompt | SAM mask | Overlay', cv.resize(view, (1200,400)))
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == '__main__':
    main()
