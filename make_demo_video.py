"""Stitch the per-camera recordings of a LIVE run into one side-by-side demo video (+ GIF).

Each display worker saves `<cam>_annotated.mp4` plus `<cam>_annotated.frames.csv`, which holds
the wall-clock time each frame was shown. This script replays all cameras on one shared clock,
so the output is what the live windows showed, at real-time speed. Frames are not re-processed,
interpolated or re-timed.

    python main_multi_cam.py --source cam1.mp4 --source cam2.mp4 --native --show-tracks \
        --headless --save-dir out/live_run
    python make_demo_video.py --run out/live_run --out docs/media/live_demo.mp4 \
        --gif docs/media/live_demo.gif --gif-start 6 --gif-end 16
"""
import argparse
import csv
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

BG = (24, 22, 20)  # BGR
WHITE = (240, 240, 240)
GREEN = (0, 255, 0)
AMBER = (0, 176, 255)
GREY = (170, 170, 170)


def load_camera(mp4):
    times = [float(r['display_wall_s']) for r in csv.DictReader(open(mp4.with_suffix('.frames.csv')))]
    return {'name': mp4.stem.replace('_annotated', ''), 'cap': cv2.VideoCapture(str(mp4)),
            'times': times, 'next': 0, 'frame': None}


def text(img, s, xy, scale=0.55, colour=WHITE, thick=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def banner(width, title, subtitle):
    img = np.full((64, width, 3), BG, np.uint8)
    text(img, title, (14, 26), 0.72, WHITE, 2)
    text(img, subtitle, (14, 52), 0.5, (200, 200, 200))
    return img


def legend(width, note):
    img = np.full((40, width, 3), BG, np.uint8)
    x = 14
    for colour, label in [(GREEN, 'face matched now'), (AMBER, 'name held by track memory'),
                          (GREY, 'tracked, not identified yet')]:
        cv2.rectangle(img, (x, 13), (x + 22, 27), colour, 2 if colour != GREY else 1)
        text(img, label, (x + 30, 26), 0.5)
        x += 40 + cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 20
    (tw, _), _ = cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    text(img, note, (width - tw - 14, 26), 0.42, (160, 160, 160))
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, required=True, help='--save-dir of a live main_multi_cam.py run')
    p.add_argument('--out', type=Path, required=True, help='output .mp4 (H.264 if ffmpeg is on PATH)')
    p.add_argument('--gif', type=Path, help='optional GIF of a highlight window')
    p.add_argument('--gif-start', type=float, default=0, help='seconds into the demo')
    p.add_argument('--gif-end', type=float, default=10)
    p.add_argument('--gif-width', type=int, default=960)
    p.add_argument('--gif-fps', type=float, default=10)
    p.add_argument('--fps', type=float, default=24)
    p.add_argument('--height', type=int, default=540, help='height of each camera tile')
    p.add_argument('--title', default='Live multi-camera pipeline: 2 streams on one laptop GPU (RTX 4060)')
    p.add_argument('--subtitle', default='YOLO12n -> BoostTrack + OSNet ReID -> InsightFace, 5 processes per camera. '
                                         'Recorded from the live display at real-time speed.')
    p.add_argument('--note', default='ChokePoint (c) NICTA 2011, modified: annotations added')
    a = p.parse_args()

    cams = [load_camera(m) for m in sorted(a.run.glob('*_annotated.mp4'))]
    if not cams:
        raise SystemExit(f'No *_annotated.mp4 in {a.run}')
    t0 = min(c['times'][0] for c in cams)
    t1 = max(c['times'][-1] for c in cams)
    tile_w = [int(c['cap'].get(cv2.CAP_PROP_FRAME_WIDTH) * a.height / c['cap'].get(cv2.CAP_PROP_FRAME_HEIGHT))
              for c in cams]
    gap = 6
    width = sum(tile_w) + gap * (len(cams) - 1)
    width += width % 2
    top, bottom = banner(width, a.title, a.subtitle), legend(width, a.note)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp()) / 'raw.mp4'
    writer = None
    n_out = int((t1 - t0) * a.fps) + 1
    for i in range(n_out):
        t = t0 + i / a.fps
        tiles = []
        for c, w in zip(cams, tile_w):
            # Show the newest frame this camera had displayed by time t (what the window showed).
            while c['next'] < len(c['times']) and c['times'][c['next']] <= t:
                ok, frame = c['cap'].read()
                if ok:
                    c['frame'] = frame
                c['next'] += 1
            tile = np.zeros((a.height, w, 3), np.uint8) if c['frame'] is None else cv2.resize(c['frame'], (w, a.height))
            tiles.append(tile)
            tiles.append(np.full((a.height, gap, 3), BG, np.uint8))
        row = np.hstack(tiles[:-1])
        if row.shape[1] < width:
            row = np.hstack([row, np.full((a.height, width - row.shape[1], 3), BG, np.uint8)])
        canvas = np.vstack([top, row, bottom])
        if writer is None:
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'mp4v'), a.fps, canvas.shape[1::-1])
        writer.write(canvas)
    writer.release()

    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-i', str(tmp), '-c:v', 'libx264', '-crf', '22',
                        '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(a.out)], check=True)
    else:
        shutil.copy(tmp, a.out)
    print(f'Wrote {a.out} ({n_out} frames, {n_out / a.fps:.1f}s, {width}x{canvas.shape[0]})')

    if a.gif:
        if not ffmpeg:
            raise SystemExit('GIF export needs ffmpeg on PATH')
        a.gif.parent.mkdir(parents=True, exist_ok=True)
        vf = (f'trim={a.gif_start}:{a.gif_end},setpts=PTS-STARTPTS,fps={a.gif_fps},scale={a.gif_width}:-1:flags=lanczos,'
              'split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];'
              '[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle')
        subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-i', str(a.out), '-filter_complex', vf,
                        '-loop', '0', str(a.gif)], check=True)
        print(f'Wrote {a.gif} ({a.gif.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
