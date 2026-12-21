# Egg segmentation and individual tracking

[**Read the submission report**](docs/NoshTask-Report.pdf) · [**Watch the 60-second tracking video**](https://drive.google.com/file/d/1xJ_ib6CjSLqOSZtcTymp_H_uodxZAWTu/view?usp=sharing) · [Check the reported scores](tools/verify_results.py)

Can a classical algorithm reproduce masks made with a prompted segmentation model? I tested 14 approaches on 88 photos, froze the best one and evaluated it on 22 photos from different scenes. The final method reached **85.03% mean intersection over union (IoU)** against reviewed SAM masks.

There is a catch. On `egg_144`, the mask scored 80.71% even though it missed the rear egg. The video task therefore tracks each egg separately and marks estimates when a hand covers the shell.

![Frame from the MocomiKids video with the green E1 track at right and blue E2 at left](docs/tracking-example.jpg)

*Frame 603, 25.13 s. E1 started on the left. Solid boxes show observations. Dashed boxes marked EST show uncertain positions.*

## Results

| Split | Photos | Mean IoU | Median IoU | Mean Dice | Pixel precision | Pixel recall |
|---|---:|---:|---:|---:|---:|---:|
| Development | 88 | 80.74% | 92.85% | 86.07% | 85.90% | 86.26% |
| Held out | 22 | 85.03% | 95.69% | 89.09% | 97.07% | 91.68% |

IoU and Dice average per photo. Precision and recall pool pixel counts. Twelve of the 22 evaluation photos show a wood counter. Giving the four scenes equal weight gives 82.40% IoU. Grass was hardest at 65.33%. Read the [per-image results](experiments/phase6-per-image.csv) and [scene comparison](experiments/phase6-scenes.csv).

## How the pieces fit

```mermaid
flowchart TD
  A[110 photos] --> B[Prompted SAM and human review]
  B --> C[Approved mask unions]
  A --> D[88 development photos]
  D --> E[14 classical trials]
  C --> F[Compare on development set]
  E --> F
  F --> G[Freeze T13]
  A --> H[22 held-out photos]
  H --> I[Predict foreground]
  G --> I
  I --> J[Score held-out masks]
  C --> J
  G --> K[Verify initial video pair]
  L[Video shell candidates] --> K
  K --> M[Optical flow and assignment]
  M --> N[Two tracks and annotated MP4]
```

- **Reference masks.** I used a box and correction clicks for each visible egg with SAM ViT-B. The split keeps 19 visually identified scene groups intact. I used difference hashes to flag similar images for review. [Dataset notes](docs/phase1.md) · [Annotation controls](docs/phase3.md)
- **Classical prediction.** T13 fits ellipses to contours and arcs, checks colour gradients, ranks proposals and refines the mask with GrabCut. Empty ranked masks trigger an ellipse and HSV fallback. The predictor sees pixels only. [First seven trials](experiments/phase4-trials.csv) · [Next seven trials](experiments/phase5-trials.csv) · [Implementation](src/advanced.py)
- **Evaluation.** I selected T13 on mean development IoU, with a 0.005 simplicity margin. The selection was frozen in `218dc2d` before evaluation. The [failure gallery](docs/NoshTask-Report.pdf#page=6) shows the effect of foliage, shadow and partial occlusion.
- **Video.** The [general tracker](src/egg_tracking.py) uses watershed, a Kalman filter and linear assignment. The [submitted tracker](src/spin.py) assumes a continuous two-egg demonstration. It checks the initial pair with T13, then combines bright shell regions with forward and backward Lucas–Kanade flow. It uses future frames. A new camera setup requires recalibration.

| ID | Observed | Estimated | Longest gap |
|---|---:|---:|---:|
| E1 | 603 | 179 | 99 frames |
| E2 | 698 | 84 | 80 frames |

The video run processed 1,440 input frames at 1920 × 1080 and 24 fps in 57.52 seconds on my laptop. Both IDs have entries for frames 221–1002. The shared version is a 720p copy with audio. The counts describe observation coverage. No independent trajectory labels were available for measuring identity accuracy.

## Check the results without downloading data

From the repository root, use Python 3.10 or newer. The first script uses only the standard library. It checks the split IDs, scene separation, saved pixel counts, per-image scores and summary metrics. The second checks the frozen files.

```powershell
py -3.10 tools/verify_results.py
py -3.10 -m src.check_freeze
```

## Set up a fresh environment

Use PowerShell, Git and Python 3.10. The commands invoke the environment directly.

```powershell
git clone https://github.com/genocide-dj/NoshTask.git
Set-Location NoshTask
py -3.10 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt -r requirements-video.txt
& $py -m unittest discover -s tests -v
```

### Run the submitted tracker

Put an authorised local copy of the [assigned MocomiKids video](https://www.youtube.com/watch?v=Y4JyV94y2_A) in `data/video/nosh.mp4`. Use the unannotated 1080p source. SAM weights are unnecessary for this step.

```powershell
& $py -m src.phase7 inspect
& $py -m src.spin --video data/video/nosh.mp4
```

The newest directory under `outputs/phase7/spin` contains the silent MP4, trajectories, overview and run metadata. [Video instructions](docs/phase7-spin.md) include optional FFmpeg audio restoration. To make a 720p delivery copy from that restored file, use FFmpeg with `-vf scale=1280:720 -c:v libx264 -crf 24 -c:a copy`.

### Generate SAM masks and run the classical trials

Download the [original assignment archive](https://drive.google.com/file/d/1a58rACcCFnaj0ZiDoNyGbDWXunRyWziv/view?usp=sharing) to `data/downloads/egg-v1.zip`. The example uses CUDA. For CPU use `cpu` in place of `cu126` in the index URL and `--device cpu` for annotation.

```powershell
& $py -m src.prepare data/downloads/egg-v1.zip
& $py -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r requirements-sam.txt
New-Item -ItemType Directory -Force weights
curl.exe -fL --retry 3 "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth" -o weights/sam_vit_b_01ec64.pth
& $py -m src.annotate --device cuda --split dev
& $py -m src.annotate --device cuda --split eval
& $py -m src.annotate --validate
& $py -m src.phase4
& $py -m src.phase5
```

Draw one box per egg. Left-click to include missing pixels and right-click to exclude background. Press A to accept an instance, then S after all eggs are covered. See [SAM setup](docs/phase2.md).

### Replay the original held-out evaluation

The public tree excludes local SAM records, PNG exports, overlays, videos and model weights. **An exact replay requires the original approved records and exports.** Newly drawn prompts can change the reference hash. Phase 6 will stop on a different development reference set. Keep fresh annotations as a separate experiment. Use the CSV checker above to independently verify the published arithmetic.

With the original references restored, validate them and inspect the six review sheets before confirming.

```powershell
& $py -m src.annotate --validate
& $py -m src.phase6 --review
Invoke-Item .\outputs\phase6\references
# After checking every sheet
& $py -m src.phase6 --evaluate --refs-checked
```

## Sources and AI assistance

Photographs come from [Fire egg v1](https://universe.roboflow.com/fire-bf7qe/egg-vzhtr/dataset/1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The report adds segmentation masks and error overlays. Tracking frames adapt the assigned [MocomiKids clip](https://www.youtube.com/watch?v=Y4JyV94y2_A). The reference workflow uses [Meta Segment Anything](https://github.com/facebookresearch/segment-anything).

I used ChatGPT to help plan experiments, write code and tests, review failure cases, adapt the video tracker, render the video and draft documentation. I ran the pipeline locally, corrected and approved masks, reviewed outputs and published the tracking video.
