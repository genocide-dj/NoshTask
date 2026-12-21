# Phase 6 | Held-out segmentation

The Phase 5 choice was frozen at 218dc2d. Run from the repository root using the existing Phase 5 Python environment and local Phase 3 references. No model weights are needed for scoring. CUDA is useful only for re-annotation.

1. Run python -m unittest discover -s tests -v and python -m src.annotate --validate.
2. Run python -m src.phase6 --review. Open all six JPEG pages in outputs/phase6/references. Each left image has the approved SAM overlays on its right. Check every egg, including partly visible eggs. Pay particular attention to egg_121, egg_133 and egg_144. A previous count estimate can be wrong. Check the photo itself. No T13 predictions are made in review mode.
3. If needed, back up your local data directory outside Git. Use python -m src.annotate --device cuda --image egg_121 --edit with the appropriate ID. Use A for each new instance, S to save. With no pending candidate, U reopens the last accepted egg and R discards the pending candidate. Revalidate and repeat review. Record any changes and reasons before scoring.
4. Commit the evaluator, then run python -m src.phase6 --evaluate --refs-checked once. The confirmation flag records your manual check. The evaluator checks the saved reference digest and frozen files. Keep the first valid run. If a reference error is discovered later, document it and preserve both runs. Do not optimize T13 against these results.

## Reading the output

Each timestamped run in outputs/phase6/runs has 22 predicted PNG masks, 22 comparison panels and a compact results ZIP. The ZIP includes the Markdown report, quantitative tables, run metadata, error plot and best/worst panels. The qualitative text is a draft. Open the panels and describe the visual cause of at least three errors, giving IDs and evidence. Compare scene sizes and inspect any large drop in performance relative to development. Keep source photos, prompts and model checkpoints out of Git.

The primary metric is the average over images of TP / (TP + FP + FN). Dice averages 2TP / (2TP + FP + FN). Two empty masks score 1. Precision and recall sum TP, FP and FN across all pixels before division and leave undefined values blank. The chart divides matched, extra and missed areas by the union size. The score measures semantic foreground agreement with SAM. It cannot verify individual tracks. Timing covers only prediction, using one OpenCV thread with OpenCL off.

ChatGPT assisted in preparing the evaluation code, tests, instructions and report template. Document the actual review and any corrections in the submission.
