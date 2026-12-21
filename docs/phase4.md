# Phase 4 | Development experiments

Only run after correcting and validating Phase 3. From the repo root in PowerShell (Phase 1 requirements suffice for classical prediction):

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m src.annotate --validate
& $py -m unittest discover -s tests -v
& $py -m src.phase4 --image egg_101 --trial T00 --show
& $py -m src.phase4
```

The last command produces a unique timestamped directory under outputs/phase4/runs. Single-image output goes to outputs/phase4/preview. The code reads only dev images and dev reference masks during development experiments. It checks the split against the Phase 1 manifest and blocks eval previews. The predictor takes only the BGR image, trial ID and configuration. SAM and the prompt boxes never enter prediction. The separate scorer uses approved records after generating masks. CPU time reported as mean_ms is wall time around segmentation only, one OpenCV thread, without disk access, rendering or scoring. Treat timing as indicative.

## Controlled comparisons

T00 uses Gaussian smoothing and Otsu's between-class variance threshold, selecting the bright side. T01 replaces that threshold with a low saturation and high value rule in OpenCV's 8-bit HSV. T02 adds elliptical opening (erode then dilate) and closing (dilate then erode). T03 fills qualifying external contours using minimum area, solidity (area divided by convex hull area) and circularity (4 pi area divided by squared perimeter). This can fill holes or discard a merged shape. T04 adds contrast-limited local equalisation on Lab lightness before T03. T05 is reserved for the roadmap's watershed experiment, not run here.

T06 is an independent shape strategy. Fit rotated ellipses to closed edges and contours from several grey thresholds. Screen by axis sizes, aspect ratio, area agreement, skin saturation and rim gradients. For 96 perimeter angles, sample 11 offsets along the ellipse normal. Count an angle when a sufficiently strong intensity drop aligns with the outward normal. Rank by rim support, area fit, interior edge density and saturation. Skip a new ellipse if too much of it is already covered. T07 tests a bundle of stricter size and texture gates plus either edge polarity. This is exploratory. Isolate changes individually before attributing a gain to one rule. Both methods approximate the visible egg by a filled ellipse and can miss occluded eggs.

## Record results

Each run snapshots code, config, split and version hashes. summary.csv reports mean and median per-photo IoU, mean Dice, pooled foreground precision/recall and empty predictions. Both masks empty gives IoU and Dice 1. A single empty gives 0. Undefined pooled ratios are blank. Each trial has per_image.csv sorted worst first, masks, review overlays and worst.jpg. Green = intersection, red = false positives, blue = false negatives. Pixel comparisons only measure agreement with prompted SAM masks.

Copy the completed trial_log.csv to a new file under experiments. Its parameters field records the relevant configuration block; simpler trials ignore later-stage parameters. Inspect good and bad cases. Fill decision and reason_for_decision with actual findings including negative outcomes. Prefer mean dev IoU, then the simpler method within 0.005 of the maximum. Keep earlier runs. Do not report development results as held-out results. Freeze the selected recipe before evaluating on 22 photos.

ChatGPT assisted with trial design, code, tests and examples. Document your own inspection, changes and selection. Images from Fire egg v1, CC BY 4.0, https://universe.roboflow.com/fire-bf7qe/egg-vzhtr/dataset/1
