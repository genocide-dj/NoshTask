# Phase 2 | Single-image SAM check

Start with the prepared Phase 1 dataset and the project virtual environment. In PowerShell, from the project root, install the matching PyTorch packages first. Replace cu126 with cpu for a CPU-only environment.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r requirements-sam.txt
& $py -m pip check
New-Item -ItemType Directory -Force weights
curl.exe -fL --retry 3 "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth" -o weights/sam_vit_b_01ec64.pth
& $py -m unittest discover -s tests -v
& $py -m src.sam_preview --device cuda --image egg_101 --box 85 135 520 455 --show
```

The program verifies the checkpoint and input SHA-256 before inference. Use --device cpu for CPU inference. Omit --box to draw a box, then press Enter. Coordinates are left, top, right, bottom in original pixels. Press a key in the comparison window to close it.

The prompt localises one object. SAM encodes the RGB image and uses the box to predict one binary mask. This is human-prompted segmentation. No model is trained. Check for missing shell pixels or shadow leakage. The preview is not an approved reference. Repeated runs replace the same preview directory under outputs/sam/preview/egg_101. Archive it before changing the prompt if you need comparisons.

run.json contains the raw mask quality prediction (sam_predicted_iou), which can be outside [0,1]. Only comparing the output with a separate reference mask gives measured IoU. Inference seconds cover image encoding and mask prediction, excluding disk reads and model loading. Peak GPU memory records allocations by PyTorch, not total driver usage.

Sources: [Meta SAM](https://github.com/facebookresearch/segment-anything/tree/dca509fe793f601edb92606367a655c15ac00fdf), [PyTorch](https://pytorch.org/get-started/previous-versions/), [Fire egg v1, CC BY 4.0](https://universe.roboflow.com/fire-bf7qe/egg-vzhtr/dataset/1). ChatGPT assisted with code, the example box, checks and documentation. Record personal review and further changes in the submission.
