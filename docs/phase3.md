# Phase 3 | SAM reference review

Run from E:\Project\nosh after Phases 1 and 2. No new packages. One running copy at a time. Do not keep progress.csv open in Excel.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest discover -s tests -v
& $py -m src.annotate --status
& $py -m src.annotate --device cuda --image egg_114
& $py -m src.annotate --device cuda --split dev
& $py -m src.annotate --device cuda --split eval
& $py -m src.annotate --validate
```

Replace cuda with cpu if needed. Omit --split and --image to go through both sets, dev first. Single-image mode exits after saving. The model loads once per run and encodes each photograph once. A new candidate or correction calls the decoder with the box and cumulative clicks. The preview uses a scaled display but stores original image coordinates.

## Review rules

- Drag around one visible egg on the left. Release to infer. Red is pending, green is accepted. White on the right includes both. A new drag replaces only the red candidate.
- Left-click missed shell while red. Right-click unwanted background or another egg. U removes the last click, then the candidate, then reopens the last accepted instance. R clears the red candidate. To revise an earlier instance, undo in reverse order and re-add removed eggs.
- A accepts one egg into the draft. S saves a complete photograph. No pending red candidate may remain. S cannot save zero eggs. Only when no egg is visible, press E twice with no masks. K postpones a difficult image. Q quits. The next invocation revisits unfinished images. Use --image egg_114 --edit to revise a saved result. Save the corrected result with S. An unfinished edit counts as a draft until saved.
- Label visible egg surfaces only. Exclude reflections, shadows, hands, containers and hidden parts. One egg per box. Inspect small objects and touching boundaries. Check IDs 135 and 145 carefully. Unlabeled folder names do not mean empty images. Do not use E to bypass uncertainty. Log difficult cases and any corrections in your report.
- Apply the same rules to both splits. Never use eval images, reference prompts or masks for classical parameter tuning. Do not share SAM boxes with the classical detector.

## Files and recovery

The JSON records contain accepted prompts, positive (1) and negative (0) points, iteration history, model metadata, timing and lossless PNGs stored as base64. Encoder time is per frame, repeated on its objects. Decoder time is for the saved prediction. SAM quality is a raw estimate, not measured IoU. Review history records actions, not previous versions of every prediction.

- data/reference_drafts/ tracks unfinished work after a prediction or correction.
- data/reference_records/ stores approved JSON. Back up these two directories outside the project between sessions. Keep source images and Phase 1 metadata.
- data/reference_masks/ contains the per-photo union PNGs with values 0 and 255.
- data/reference_instances/ID/ contains 001.png, 002.png and so on.
- outputs/sam/review/ contains the approved red overlays. outputs/sam/progress.csv is regenerated on status checks.
- Run --validate after all 110. It checks completeness, source hashes, exact binary masks and instance agreement. Only visual inspection checks semantic quality. --rebuild regenerates exports from completed JSON records, overwriting derived files. Back up before rebuilding. It skips drafts and exits incomplete until the last approval.

Source images: Fire egg v1 (CC BY 4.0) https://universe.roboflow.com/fire-bf7qe/egg-vzhtr/dataset/1
Model: Meta SAM ViT-B as pinned in Phase 2. ChatGPT assisted with implementation, testing and documentation. Describe personal review, modifications and actual results in the final AI disclosure.
