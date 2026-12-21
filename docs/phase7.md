# Individual egg tracking

Source requested by Task 4: [Raw and Boiled Egg Spinning, MocomiKids](https://www.youtube.com/watch?v=Y4JyV94y2_A). Supply an authorised local MP4 in data/video/nosh.mp4. The program reads the file you supply and records its SHA-256. It cannot verify the online origin. The existing Python 3.10 environment needs requirements-video.txt in addition to requirements.txt. No SAM or CUDA is needed for tracking.

## Reproduce in PowerShell

    Set-Location E:\Project\nosh
    $py = ".\.venv\Scripts\python.exe"
    & $py -m pip install -r requirements-video.txt
    & $py -m unittest discover -s tests -v
    & $py -m src.check_freeze
    & $py -m src.phase7 inspect
    & $py -m src.phase7 track --start 12 --seconds 5
    & $py -m src.phase7 track

Choose a preview time where eggs are visible. Inspect samples.jpg and masks.jpg under outputs/phase7/inspect before processing the whole file. Samples are independent detections. Their boxes do not have identities. The short run confirms whether motion is tracked. A full run starts at frame zero, including any intertitles. If a video has variable frame timing, convert to a constant frame rate first. The silent MP4 uses the source nominal FPS and pads odd dimensions by one pixel.

## Optional video calibration

Run python -m src.video_setup --time 12 (replace 12 with a sampled time in seconds). Draw the whole movement area, then a tight box on one unobstructed egg. Press Enter after each box or C to skip. Copy the printed --roi X Y WIDTH HEIGHT and --diameter D options to both inspect and track. Values refer to the original frame in pixels. A fixed region may exclude eggs after camera changes. Use a full frame and omit diameter if scale varies greatly. Recheck all samples.

The default mode uses the existing T13 predictor in a resized video crop. The split and frozen code are unchanged. A separate --mode bright option uses HSV and morphology for light shells on a contrasting background. It can also select white titles, hands or reflections. If used, report this as a video-specific change. Never quote T13's still-image IoU as tracking accuracy.

## Data association

1. Resize the region to at most 640 pixels on its longer side. Split mask components using the Phase 5 distance peaks and watershed. Reject unlikely sizes, shapes and weak solidity. The defaults are starting estimates. A diameter sets the expected geometric mean of box width and height.
2. Each track holds x, y and two velocity components in pixels per frame. A constant-velocity Kalman filter predicts the next centre. Match detections with SciPy linear_sum_assignment using normalised distance, size ratio and a small gap penalty. Dummy columns allow missed matches. Each detection is used at most once.
3. Confirm after two consecutive hits (--hits). Predict through short gaps (--gap 0.30 seconds). Grey question marks indicate predictions during the first part of a gap. Longer predictions stay in the CSV until expiry. A frame difference above --cut 48 resets tracks. New IDs are never recycled. Hard cuts, occlusion and rapid motion can cause switches. No identity association is claimed across cuts. The tracker does not classify raw versus boiled eggs or measure spin speed.

## Validation

Each timestamped track folder has tracked.mp4, tracks.csv, frames.csv, overview.jpg and run.json. The results ZIP contains just the CSV, JSON and overview. Keep the video outside Git. Frames are zero-based, time is frame index divided by nominal FPS, positions are filtered centres in source pixels. The observed count excludes predictions and tentative detections. Confirmed IDs count track segments, not distinct physical eggs. Processing FPS includes capture, detection, tracking and writing, excluding source hashing and final output checks.

Watch the full output once at reduced speed. Log timestamps for first sightings, hand occlusions, contact, spinning, stops, departures and shot changes. In each continuous shot follow one physical egg at a time. Record missed, duplicated or switched IDs and labels on non-eggs. Review frames.csv at those times. Check run.json for warnings and output length. Preserve settings and failed trials. Once satisfied, upload the annotated clip to Drive with suitable viewing permissions and include the link in the final assignment PDF.

ChatGPT helped prepare the pipeline, instructions and synthetic tests. Actual tracking performance requires inspection of the assigned clip.
