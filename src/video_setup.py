"""Optional calibration. Draw the tracking region and one representative egg."""
import argparse
from pathlib import Path
import cv2 as cv
from .phase7 import capture, rectangle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', type=Path, default=Path('data/video/nosh.mp4'))
    p.add_argument('--time', type=float, required=True)
    args = p.parse_args()
    cap = capture(args.video)
    try:
        if args.time < 0 or (args.time and not cap.set(cv.CAP_PROP_POS_MSEC, 1000*args.time)):
            p.error('Choose a time within the clip')
        ok, frame = cap.read()
        if not ok:
            p.error('Cannot read that time')
    finally:
        cap.release()
    h,w = frame.shape[:2]
    scale = min(1,1100/w,680/h)
    shown = cv.resize(frame, None, fx=scale, fy=scale)

    def select(title):
        try:
            box = cv.selectROI(title,shown,showCrosshair=True,fromCenter=False)
            return tuple(round(x/scale) for x in box)
        finally:
            cv.destroyAllWindows()

    x,y,a,b = select('Draw entire movement area | ENTER accepts | C uses full frame')
    roi = rectangle((x,y,min(a,w-x),min(b,h-y)) if a and b else None,w,h)
    _,_,a,b = select('Draw tightly around ONE egg | ENTER accepts | C skips size filter')
    print('Append these options to inspect and track commands:')
    print('--roi', *roi, '--diameter', round((a*b)**.5))


if __name__=='__main__':
    main()
