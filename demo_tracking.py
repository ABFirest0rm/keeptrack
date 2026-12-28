"""Deterministic, frame-complete tracking export; no faces, queue drops or stale boxes.

python demo_tracking.py --source ../data/mot15/TUD-Stadtmitte --output out/tud_demo
"""
import argparse
import configparser
import csv
import hashlib
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent

class TrackHistory:
    """Track-output gaps, not ground-truth occlusion or correctness labels."""
    def __init__(self, fps, minimum_gap):
        self.fps, self.minimum_gap = fps, minimum_gap
        self.last, self.paths, self.events, self.badges = {}, {}, [], {}
    def update(self, tracks, frame):
        for row in tracks:
            tid = int(row[4])
            previous = self.last.get(tid)
            if previous is not None and frame-previous-1 >= self.minimum_gap:
                event = {'frame':frame,'id':tid,'last_frame':previous,
                         'missing_frames':frame-previous-1,
                         'missing_seconds':round((frame-previous-1)/self.fps,3)}
                self.events.append(event)
                self.badges[tid] = (frame+round(self.fps),event['missing_seconds'])
                self.paths[tid] = deque(maxlen=30)
            self.last[tid] = frame
            self.paths.setdefault(tid, deque(maxlen=30)).append((int((row[0]+row[2])/2),int(row[3])))

def color(tid):
    return tuple(int(x) for x in (np.random.default_rng(tid).integers(90,255,3)))

def render(frame, tracks, history, number, fps, title, panel_width):
    image = frame.copy()
    for row in tracks:
        x1,y1,x2,y2 = map(int,row[:4]); tid=int(row[4]); c=color(tid)
        cv2.rectangle(image,(x1,y1),(x2,y2),c,2)
        label=f'ID {tid}'
        badge=history.badges.get(tid)
        if badge and number <= badge[0]: label += f' | BACK {badge[1]:.2f}s'
        cv2.putText(image,label,(max(0,x1),max(18,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),4,cv2.LINE_AA)
        cv2.putText(image,label,(max(0,x1),max(18,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,.5,c,1,cv2.LINE_AA)
        pts=np.asarray(history.paths[tid],np.int32)
        if len(pts)>1: cv2.polylines(image,[pts],False,c,1)
    h,w=image.shape[:2]
    height=round(h*panel_width/w)//2*2
    image=cv2.resize(image,(panel_width,height))
    canvas=cv2.copyMakeBorder(image,72,74,0,0,cv2.BORDER_CONSTANT,value=(22,24,30))
    lines=[(title,25),(f'Frame {number} | source {(number-1)/fps:.2f}s | visible {len(tracks)}',53),
           ('BACK = same tracker ID after an output gap',height+98),
           ('Review video to confirm the person; IDs are local to each panel',height+124)]
    for text,y in lines: cv2.putText(canvas,text,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.48,(230,235,240),1,cv2.LINE_AA)
    return canvas

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source',type=Path,required=True,help='Video file or MOT sequence directory')
    p.add_argument('--output',type=Path,required=True,help='New output directory (refuses overwrite)')
    p.add_argument('--fps',type=float,help='Override missing/incorrect source FPS')
    p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--max-age-seconds',type=float,default=2)
    p.add_argument('--minimum-gap',type=int,default=3)
    p.add_argument('--conf',type=float,default=.25)
    p.add_argument('--imgsz',type=int,default=960)
    p.add_argument('--panel-width',type=int,default=640)
    p.add_argument('--device',default=None)
    args=p.parse_args()
    if not args.source.exists(): p.error('Source does not exist')
    if args.max_age_seconds<=0 or args.minimum_gap<1 or args.panel_width<320 or args.panel_width%2 or args.max_frames<0: p.error('Invalid age/gap/width/frame limit')
    if args.fps is not None and args.fps<=0: p.error('FPS must be positive')
    if not 0<args.conf<1: p.error('Confidence must be in (0,1)')
    if args.output.exists(): p.error('Output already exists; choose a new directory')
    import torch
    from ultralytics import YOLO
    from boxmot import BoostTrack
    import importlib.metadata as metadata
    device=args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    cap=None
    if args.source.is_dir():
        cfg=configparser.ConfigParser(); cfg.read(args.source/'seqinfo.ini')
        fps=args.fps or cfg.getfloat('Sequence','frameRate',fallback=0)
        images=sorted((args.source/'img1').glob('*.jpg'))
        if not images: p.error('No img1/*.jpg frames')
        frames=(cv2.imread(str(path)) for path in images)
        expected=len(images)
    else:
        cap=cv2.VideoCapture(str(args.source))
        if not cap.isOpened(): p.error('Cannot open video')
        fps=args.fps or cap.get(cv2.CAP_PROP_FPS)
        expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        def video_frames():
            while True:
                ok,frame=cap.read()
                if not ok: break
                yield frame
        frames=video_frames()
    if not fps or not np.isfinite(fps) or fps<=0: p.error('Source FPS unavailable; specify --fps')
    weights=ROOT/'osnet_x0_25_msmt17.pt'; detector_path=ROOT/'yolo12n.pt'
    if not weights.exists() or not detector_path.exists(): p.error('Local model weights missing')
    max_age=max(1,round(args.max_age_seconds*fps))
    model=YOLO(str(detector_path))
    trackers={name:BoostTrack(reid_weights=weights,device=torch.device(device),half=False,
                             with_reid=reid,use_ecc=False,max_age=max_age,min_hits=1,det_thresh=args.conf)
              for name,reid in [('motion',False),('reid',True)]}
    histories={name:TrackHistory(fps,args.minimum_gap) for name in trackers}
    args.output.mkdir(parents=True)
    outputs={name:(args.output/f'{name}_tracks.csv').open('w',newline='') for name in trackers}
    csvs={name:csv.writer(f) for name,f in outputs.items()}
    for w in csvs.values(): w.writerow(['frame','id','x1','y1','x2','y2','confidence'])
    writers={}; count=0; started=time.perf_counter(); timings=[]
    try:
        with torch.inference_mode():
            for number,frame in enumerate(frames,1):
                if args.max_frames and number>args.max_frames: break
                if frame is None: raise RuntimeError(f'Cannot decode frame {number}')
                tick=time.perf_counter()
                result=model.predict(frame,classes=[0],conf=args.conf,imgsz=args.imgsz,device=device,verbose=False)[0]
                boxes=result.boxes
                det=np.column_stack((boxes.xyxy.cpu().numpy(),boxes.conf.cpu().numpy(),boxes.cls.cpu().numpy())).astype(np.float32)
                panels=[]
                for name,tracker in trackers.items():
                    # Advance on EVERY frame, including a genuine (0,6) empty detection array.
                    tracks=tracker.update(det.copy(),frame).astype(np.float32)
                    histories[name].update(tracks,number)
                    for row in tracks: csvs[name].writerow([number,int(row[4]),*map(float,row[:4]),float(row[5])])
                    panels.append(render(frame,tracks,histories[name],number,fps,
                                         'BoostTrack | appearance '+('ON (OSNet)' if name=='reid' else 'OFF'),args.panel_width))
                timings.append(time.perf_counter()-tick)
                comparison=np.hstack(panels)
                for name,img in [('comparison',comparison),('reid',panels[1])]:
                    if name not in writers:
                        h,w=img.shape[:2]
                        writers[name]=cv2.VideoWriter(str(args.output/f'{name}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
                        if not writers[name].isOpened(): raise RuntimeError('Video encoder failed')
                    writers[name].write(img)
                count=number
                if number%50==0: print(f'Processed {number}/{min(expected,args.max_frames) if args.max_frames else expected}',flush=True)
    finally:
        for w in writers.values(): w.release()
        for f in outputs.values(): f.close()
        if cap is not None: cap.release()
    summary={'source':str(args.source.resolve()),'frames':count,'source_fps':fps,
             'source_duration_seconds':count/fps,'wall_seconds':time.perf_counter()-started,
             'processing_ms_median':float(np.median(timings)*1000) if timings else None,
             'processing_ms_p95':float(np.percentile(timings,95)*1000) if timings else None,
             'note':'Offline two-tracker export. Processing times include both trackers and rendering, not export encoding. Not live FPS or accuracy. Gap returns require visual confirmation; do not prove ReID benefit.',
             'max_age_frames':max_age,'detector_confidence':args.conf,'imgsz':args.imgsz,'device':device,
             'versions':{n:metadata.version(n) for n in ['torch','ultralytics','boxmot','opencv-python']},
             'model_sha256':{path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in [weights,detector_path]},
             'tracks':{name:len(h.last) for name,h in histories.items()},
             'gap_returns':{name:h.events for name,h in histories.items()}}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': main()
