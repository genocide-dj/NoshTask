# NoshTask • Dataset preparation

Use the original [assignment ZIP](https://drive.google.com/file/d/1a58rACcCFnaj0ZiDoNyGbDWXunRyWziv/view?usp=sharing) in data/downloads/egg-v1.zip. Source is [Fire, egg v1 on Roboflow Universe](https://universe.roboflow.com/fire-bf7qe/egg-vzhtr/dataset/1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original JPEG bytes are preserved under new local names. Thumbnails are resized and labelled for review. The ZIP contains 110 images including two Unlabeled files, IDs 135 and 145. Inspect these during mask review.

Run in the repository root on Windows with Python 3.10.

```powershell
py -3.10 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m unittest discover -s tests -v
& $py -m src.prepare data/downloads/egg-v1.zip
```

## Split design

The old train, valid and test folders are pooled. A visual review of the supplied thumbnails suggested 19 scene groups based on repeated backgrounds, objects and capture setups. These are proposed groups, not verified capture sessions. No model scores were used. metadata/groups.csv records each decision and source SHA-256. Four whole groups give exactly 22 eval images (wood counter 12, grass 5, patterned mat 3 and printer 2). The other 15 groups give 88 dev images. This is a scene holdout with a heavy multi-egg component. The evaluation is small and may not represent all environments.

Check outputs/audit/dev.jpg and eval.jpg before starting experiments. Inspect the lowest Hamming distances in closest.csv for possible shared scenes. A difference hash compares horizontal neighbours on a 9 by 8 grayscale thumbnail. Neither a low nor high distance proves independence. Review the original images when uncertain. Once verified, keep metadata/splits.csv fixed and tune only with dev. Read paths from metadata/manifest.csv and use the split field instead of the original export folders. Never use generated reference masks as inputs to the classical method.

Each run validates image count, identity, dimensions and group separation. Existing different raw files or metadata are protected. If the grouping needs correction before development, preserve the previous manifest and splits outside this folder, document the reason and regenerate both files. The audit previews are regenerated on each run.

## AI assistance

ChatGPT helped plan the workflow, review scene groups, draft the dataset preparation script, tests and setup instructions. Record personal review, corrections and any further AI assistance in the final report.
