"""Stitch a folder of numbered JPEG frames (e.g. a ChokePoint sequence) into an MP4.

    python frames_to_video.py <frames_dir> <out.mp4> [--fps 30] [--start 0] [--end N]
"""
import argparse
from pathlib import Path

import cv2

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("frames_dir")
    p.add_argument("out")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--start", type=int, default=0, help="first frame index to include")
    p.add_argument("--end", type=int, default=None, help="last frame index (exclusive)")
    args = p.parse_args()

    frames = sorted(Path(args.frames_dir).glob("*.jpg"))[args.start:args.end]
    if not frames:
        raise SystemExit(f"No .jpg frames found in {args.frames_dir}")
    h, w = cv2.imread(str(frames[0])).shape[:2]
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    for f in frames:
        writer.write(cv2.imread(str(f)))
    writer.release()
    print(f"Wrote {len(frames)} frames ({w}x{h}) to {args.out}")
