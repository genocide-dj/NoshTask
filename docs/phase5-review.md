# Phase 5 | Selecting the classical egg mask

Select T13 for the held-out evaluation. The rule was highest mean per-image development IoU, preferring a simpler method within 0.005. T12 trails by 0.056895, outside that margin. All 14 trials used the same 88 development IDs. Phase 4 and 5 recorded identical split and development reference hashes. The 22 evaluation images have no scores in this comparison.

| Method | Mean IoU | Mean Dice | Pooled precision | Pooled recall | Mean ms |
|---|---:|---:|---:|---:|---:|
| T07 refined ellipse | 34.67% | 39.21% | 83.68% | 36.94% | 27.96 |
| T12 ranked | 75.05% | 81.89% | 94.73% | 79.33% | 121.25 |
| T13 hybrid | 80.74% | 86.07% | 85.90% | 86.26% | 248.32 |

T13 improved mean IoU by 46.07 percentage points over T07. Compared with T12, it trades precision and time for higher overlap and recall. The measured T13 95th percentile was 389.77 ms. These are single-thread OpenCV segmentation timings excluding disk access and rendering. Video throughput still needs a separate measurement.

## What the selected algorithm does

Generate ellipse proposals from contours and arcs. Check whether colour gradients align with the ellipse boundary. Rank by shape and interior appearance, then suppress overlapping proposals. For a nonempty ranked mask, try GrabCut and retain the starting mask if refinement fails its safety checks. With no ranked proposal, try T07 and finally T01 HSV thresholding. The prediction never uses the SAM score to choose a branch.

Compare the union of predicted egg pixels to the union of approved SAM masks. IoU = TP / (TP + FP + FN). Dice = 2TP / (2TP + FP + FN). Each image gets equal weight in these means. Precision and recall pool pixel counts across images. A high union score cannot establish that each egg was separated or tracked.

## Where it failed

Median IoU was 92.85%. Of 88 images, 52 reached at least 90% IoU and 11 fell below 50%. The T13 failure panel shows why a returned mask can still be misleading.

- egg_112 has 6,840 false-positive pixels and zero true positives. The small predicted region sits above and left of the egg on the tissue box. On egg_109 just one pixel overlaps.
- egg_044 has only 53 overlapping pixels. The small prediction near the hand misses almost the entire backlit egg.
- egg_078 captures a narrow part of the shell against powder. There are 51,622 missed pixels and only 124 extra pixels.
- The three fallback images, egg_027, egg_041 and egg_036, all used T01 against powder. Each included over 140,000 extra pixels. The fallback eliminated empty masks but gave poor boundaries.

## Reproduction and handoff

Run python -m src.phase5 with the approved development references. See docs/phase5.md for details. The original run started from db4dc1a with new source files still untracked. See experiments/phase5-run.json for the actual source hashes and versions. The trial log retains unsuccessful attempts. The per-image file covers T13 only.

Run python -m src.check_freeze from the repository root to verify source, settings, split and saved T13 table with LF-normalised hashes and recompute mean IoU. This check does not rerun predictions or verify local masks. Preserve the original run archive. Commit the choice before evaluation. Score T13 alone on the 22 held-out images and report failures without retuning on them.

ChatGPT assisted with code, metric checks, interpretation and drafting these selection notes.
