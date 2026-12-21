# Task 4 | Tracking the two spinning eggs

Source: [MocomiKids, Raw and Boiled Egg Spinning](https://www.youtube.com/watch?v=Y4JyV94y2_A). Keep the supplied 1920 x 1080, 24 FPS video at data/video/nosh.mp4. The video SHA-256 for this run is e3e885196541b7b475a1218f67ffedd385d0fc2fca9884971de2bb348469ca6b.

## Reproduce

Keep all original Phase 7 files. Use the existing environment with requirements-video.txt installed. From the repository root run:

    .\.venv\Scripts\python.exe -m unittest discover -s tests -v
    .\.venv\Scripts\python.exe -m src.check_freeze
    .\.venv\Scripts\python.exe -m src.spin

Find the timestamped directory in outputs/phase7/spin. The OpenCV tracked.mp4 is silent. The review ZIP contains a CSV, a summary and an overview. To restore audio and encode H.264 with FFmpeg installed, use PowerShell:

    $run = Get-ChildItem .\outputs\phase7\spin -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    ffmpeg -i "$($run.FullName)\tracked.mp4" -i .\data\video\nosh.mp4 -map 0:v -map "1:a?" -c:v libx264 -crf 18 -preset veryfast -pix_fmt yuv420p -c:a aac -t 60 -movflags +faststart "$($run.FullName)\Nosh-Egg-Tracking.mp4"

## Why adapt the baseline?

The initial T13 inspection found only one box at 21.79, 27.25 and 32.67 seconds. A hand partly hides an egg. A generic 0.3 second gap would risk fragmenting the track. This alternate offline pipeline assumes two eggs in one continuous tabletop demonstration. It keeps the still-image evaluation and general tracker unchanged.

T13 verifies the initial pair against bright shell components. E1 starts at left and E2 at right. IDs are retained across movement, never reassigned by left/right order. For the 480 x 270 analysis frames, require all BGR values at least 178, apply a 7-pixel elliptical opening and filter by area, dimensions, fill and vertical location. See shells() for the exact limits. This calibration suppresses text, shirts and reflections for this clip.

Median pyramidal Lucas-Kanade flow estimates the displacement over each previous egg location. Linear assignment matches those positions to current shell boxes within 55 working pixels. When a shell disappears, a backward flow pass from the next observation helps limit drift. A proximity guard, observed horizontal range and final position hold constrain estimates. Gaps beyond five seconds are omitted. This uses future frames and is intended for recorded video. It does not measure spin or infer egg type.

## Results and limitations

The run exported 1,440 frames. Frames 221 through 1002 inclusive have two IDs. The rest include title and explanatory screens. E1 had 603 detector updates and 179 estimated positions. E2 had 698 updates and 84 estimates. Solid boxes are measurements. Dashed EST boxes are uncertain, especially while the hand is moving. The longest gaps were 99 and 80 frames. Inspect pickup, return and release at 19–24 and 27–34 seconds. No independently labelled trajectories were available to measure tracking accuracy or establish zero switches.

ChatGPT helped with code, calibration, tests, review and rendering. This is a clip-specific adaptation. A new setting needs separate validation. Credit the source and check permission before public redistribution.
