# Phase 4 development review

The seven trials used the same 88 development photographs, with no held-out evaluation images. SAM masks serve as reference labels. IoU and Dice are averaged by photograph. Precision and recall pool pixel counts across photographs. All scores in the CSV files are fractions. Empty prediction means no predicted foreground. Zero overlap also includes predictions entirely outside the reference.

The run metadata records 9777fe4 as the base revision before the Phase 4 files were committed. The recorded hash identifies the actual algorithm file. T05 was reserved for a separate experiment. See the trial log for parameters and proposed decisions.

T07 is the strongest mean IoU candidate (34.67%), yet the median is zero. It exceeded 0.80 IoU on 18 photos, missed all foreground on 45 and returned empty masks on 40 of those. The four keyboard photos averaged 86.0% IoU. All eight tissue-box photos scored zero. On the six pink-bowl photos T01 averaged 54.4% against T07's 6.4%. These small groups are diagnostics, not estimates of generalisation.

## Failure evidence

- egg_024 is backlit. T01 selects the bright background and misses nearly the entire dark egg.
- egg_004 has a pale towel and a white shell. T07 returns no pixels.
- egg_005 has a nonempty T07 output on the wrong part of the photo. An empty-mask fallback alone cannot repair it.

## Proposed Phase 5 check

Use T07 if it has any foreground and otherwise use T01. This test uses only predicted foreground area for selection. In the saved CSV files that area equals TP + FP. Selecting a whole row per image allows a retrospective calculation without merging any masks. The 48 T07 and 40 T01 rows give mean IoU 0.462967, median IoU 0.412911, mean Dice 0.555770, pooled precision 0.326072 and recall 0.771144. This is a post-hoc development replay. Rerun on actual masks and measure runtime before adopting the change. No evaluation scores are reported.

AI assistance: ChatGPT helped design and implement the trials, recompute scores, inspect reported failure examples and draft the experiment decisions. Review the decisions against the saved examples and record independent conclusions before submission.
