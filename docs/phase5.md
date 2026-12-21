# Phase 5 | Development experiments

Use the Phase 1 environment with the Phase 3 approved annotations and unchanged Phase 4 modules. No training, external weights or SAM prompts enter these predictions. The runner scores only the original 88 development IDs. Keep the 22 evaluation images sealed until model selection is finished.

## PowerShell

```powershell
Set-Location E:\Project\nosh
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest discover -s tests -v
& $py -m src.phase5 --image egg_114 --trial T08 T10 T12 T13 --show
& $py -m src.phase5
```

Advance with any key in the preview window. Omit --show for file output only. Preview results are under outputs/phase5/preview. Complete comparisons are under outputs/phase5/runs, with a timestamp and a results ZIP. One full run generates 616 predictions. The -m command must run from the project root. --trial T12 alone runs only that method. Avoid using a partial run as the full comparison.

## What each trial tests

| ID | Parent | Change | Check |
|---|---|---|---|
| T05 | T02 | Find high interior distance peaks, seed watershed in each connected component and keep the foreground labels. | Separation may remove ridge pixels. Union IoU alone cannot establish correct instance counts. |
| T08 | T07 | Run HSV T01 only on empty T07 outputs. | Compare with Phase 4 replay. A nonempty wrong prediction stays wrong. |
| T09 | T01 | Compare each pixel with a Gaussian-weighted neighbourhood, then filter using saturation and brightness. | Local contrast can help shadows but can lose uniform shell interiors. |
| T10 | T06 | Generate ellipse hypotheses from full contours and partial arcs in multiple planes at 320 pixels. Use the strongest absolute normal gradient across BGR. | Dark and light rims both qualify. Keys and textured details can also vote. |
| T11 | T10 | Use GrabCut with high-confidence cores and an expanded uncertainty band. | Look for leakage into the background or removal of small eggs. |
| T12 | T10 | Rank using texture, saturation, intensity variation, size and aspect ratio. Suppress overlapping proposals. | Test the balance of missed objects against precision. These changes are a bundle. |
| T13 | T12 | Try GrabCut on a ranked mask. If no ranked mask exists, use T08. | Compare successful edge corrections with poor fallback results and latency. |

The branches are experiments, not seven sequential stages. T05 returns the binary union to the scorer. Call watershed() directly for integer labels. T12 is the non-GrabCut comparator for T13. T13 falls back only when T12 is empty. It does not check IoU to select predictions.

## Why the boundary evidence works

At each sampled point on a rotated ellipse, project the colour gradients onto the normal and tangent. Use the maximum of abs(normal) minus 1.5 times abs(tangent) across channels, floored at zero. Check 72 directions and offsets of -4 through +4 pixels. Reward support near the proposed perimeter. This tests boundary alignment even for a darker egg against a brighter surface. The quality score is heuristic and has no probability interpretation.

The ranked branch penalises busy interiors, high saturation, large intensity variation and implausible aspect ratios. Large, smooth false positives remain possible. The GrabCut stage starts with eroded sure foreground, probable foreground, a narrow probable-background band and definite exterior. If seeds are degenerate or retention and growth limits fail, keep the original prediction. A fixed RNG seed improves repeatability. There is no manual box supplied to GrabCut.

## Reading results

summary.csv contains mean and median per-image IoU, mean Dice, pooled precision and recall, mean and P95 algorithm time in milliseconds, empty predictions and complete misses. An empty result has no positive pixels. A zero-overlap result misses every reference foreground pixel, even if it labelled some other region. Scenes and per-image metrics expose failures that averages hide. Per-image route identifies fallback use. The review panels show original, SAM, prediction and disagreement. Green is correct, red is extra, blue is missed. Segmentation timings include all branches executed by the trial. They exclude disk access, checks and visualisation. CPU uses one OpenCV thread and OpenCL is disabled.

The ZIP contains results, parameters, run metadata, failure panels and the experiment log. Source snapshots and full mask sets stay in the local run directory. Each run is separate. If your approved masks changed, rerun Phase 4 on the same references before comparing. The log stores adjustable parameters. Fixed constants such as arc lengths and score weights are in the hashed source snapshots. Complete the decision columns after reviewing outputs and preserve unsuccessful trials. Use the original mean-dev-IoU rule and prefer a simpler option within 0.005 of the best, considering Phase 4 methods too. No score target is guaranteed.

AI assistance: ChatGPT helped with the experimental design, code, tests and preview checks. Document your own observations and actual changes. Development images from Fire egg v1 (CC BY 4.0), https://universe.roboflow.com/fire-bf7qe/egg-vzhtr/dataset/1
