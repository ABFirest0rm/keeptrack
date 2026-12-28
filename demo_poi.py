"""Frame-complete person-of-interest demo, using face -> track identity association.

All people are tracked internally. Only selected gallery identities get boxes.
A remembered face label follows a live tracker ID; this is not global identity recovery.
"""
import argparse
import csv
import json
import time
from pathlib import Path
import cv2
import numpy as np
from demo_tracking import TrackHistory, color

ROOT=Path(__file__).resolve().parent

class IdentityMemory:
    def __init__(self, required=2):
        self.required=required
        self.pending={}
        self.known={}
        self.events=[]
        self.identity_track={}  # Identity persists across local tracker-ID changes.
    def observe(self, matches, frame):
        for tid, match in matches.items():
            name=str(match['name']); old=self.known.get(tid)
            if old and old['name'] != name:
                del self.known[tid]
                self.events.append({'frame':frame,'event':'conflict_cleared','track_id':tid,'old':old['name'],'new':name})
            previous=self.pending.get(tid)
            count=previous[1]+1 if previous and previous[0]==name else 1
            self.pending[tid]=(name,count)
            if count>=self.required:
                if not old or old['name']!=name:
                    previous_tid=self.identity_track.get(name)
                    recovered=previous_tid is not None and previous_tid!=tid
                    self.events.append({'frame':frame,'event':'face_reidentified' if recovered else 'face_confirmed',
                                        'track_id':tid,'previous_track_id':previous_tid,'identity':name,'score':float(match['conf'])})
                    if recovered:
                        self.known.pop(previous_tid,None)
                        self.pending.pop(previous_tid,None)
                    self.identity_track[name]=tid
                self.known[tid]={'name':name,'score':float(match['conf']),'face_frame':frame}
    def expire(self, history, frame, max_age):
        for tid in list(self.pending):
            if frame-history.last.get(tid,frame)>max_age:
                self.pending.pop(tid,None); self.known.pop(tid,None)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gallery',type=Path,default=ROOT/'face_db/bgr')
    p.add_argument('--poi',action='append',help='Gallery identity to highlight; repeat. Default: all enrolled identities.')
    p.add_argument('--fps',type=float,default=None,help='Required for image folders')
    p.add_argument('--start-frame',type=int,default=0,help='Zero-based source frame, no state carried in')
    p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--face-every',type=int,default=5)
    p.add_argument('--face-threshold',type=float,default=.5)
    p.add_argument('--confirmations',type=int,default=2)
    p.add_argument('--max-age-seconds',type=float,default=2)
    p.add_argument('--no-reid',action='store_true')
    p.add_argument('--face-until',type=int,default=0,help='Optional last processed frame for face inference (controlled tracking-only continuation)')
    args=p.parse_args()
    if args.output.exists(): p.error('Choose a new output folder; existing output is preserved')
    if not args.source.exists(): p.error('Source missing')
    if args.face_every<1 or args.confirmations<1 or args.start_frame<0 or args.max_frames<0 or args.max_age_seconds<=0: p.error('Invalid timing options')
    import torch
    from ultralytics import YOLO
    from boxmot import BoostTrack
    from get_models_transforms import get_face_rec_model
    from face_rec_fn import recognize_faces
    from match_fbbox_to_tbbox_fn import match_fbbox_to_tbbox
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    gallery=torch.load(args.gallery/'face_db.pt',map_location=device,weights_only=True)
    names=np.load(args.gallery/'name_map.npy',allow_pickle=False)
    wanted=set(args.poi or names.tolist())
    if wanted-set(names.tolist()): p.error('Requested identity is not in the gallery')
    cap=None
    if args.source.is_dir():
        paths=sorted(args.source.glob('*.jpg'))[args.start_frame:]
        if not paths: p.error('No JPG frames')
        fps=args.fps
        frames=(cv2.imread(str(path)) for path in paths)
        total=len(paths)
    else:
        cap=cv2.VideoCapture(str(args.source)); fps=args.fps or cap.get(cv2.CAP_PROP_FPS)
        cap.set(cv2.CAP_PROP_POS_FRAMES,args.start_frame)
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))-args.start_frame
        def iterate():
            while True:
                ok,frame=cap.read()
                if not ok: break
                yield frame
        frames=iterate()
    if not fps or not np.isfinite(fps) or fps<=0: p.error('Valid FPS is required')
    max_age=round(fps*args.max_age_seconds)
    model=YOLO(str(ROOT/'yolo12n.pt'))
    tracker=BoostTrack(reid_weights=ROOT/'osnet_x0_25_msmt17.pt',device=device,half=False,
                      with_reid=not args.no_reid,use_ecc=False,max_age=max_age,min_hits=1,det_thresh=.25)
    face_model=get_face_rec_model()
    memory=IdentityMemory(args.confirmations); history=TrackHistory(fps,3)
    args.output.mkdir(parents=True)
    writer=None; count=0; started=time.perf_counter(); matched_frames=0
    log=(args.output/'tracks.csv').open('w',newline=''); rows=csv.writer(log)
    rows.writerow(['source_frame','track_id','identity','shown','face_last_frame','x1','y1','x2','y2'])
    try:
        with torch.inference_mode():
            for number,frame in enumerate(frames,1):
                if args.max_frames and number>args.max_frames: break
                if frame is None: raise RuntimeError('Undecodable source frame')
                source_frame=args.start_frame+number
                result=model.predict(frame,classes=[0],conf=.25,imgsz=960,device=str(device),verbose=False)[0]
                b=result.boxes
                det=np.column_stack((b.xyxy.cpu().numpy(),b.conf.cpu().numpy(),b.cls.cpu().numpy())).astype(np.float32)
                tracks=tracker.update(det,frame).astype(np.float32)
                history.update(tracks,source_frame); memory.expire(history,source_frame,max_age)
                face_on=not args.face_until or number<=args.face_until
                if (number-1)%args.face_every==0 and len(tracks) and face_on:
                    fb,fn,fc=recognize_faces(face_model,frame,gallery,names,conf=args.face_threshold)
                    _,_,_,matches=match_fbbox_to_tbbox(fb,tracks,fn,fc)
                    memory.observe(matches,source_frame)
                image=frame.copy(); shown=0
                for row in tracks:
                    tid=int(row[4]); ident=memory.known.get(tid)
                    visible=bool(ident and ident['name'] in wanted)
                    rows.writerow([source_frame,tid,ident['name'] if ident else '',int(visible),ident['face_frame'] if ident else '',*map(float,row[:4])])
                    if not visible: continue
                    shown+=1; x1,y1,x2,y2=map(int,row[:4]); c=color(tid)
                    fresh=source_frame-ident['face_frame']<args.face_every
                    state='FACE MATCH' if fresh else 'TRACK MEMORY'
                    badge=history.badges.get(tid)
                    if badge and source_frame<=badge[0]: state=f'SAME TRACK BACK ({badge[1]:.2f}s gap)'
                    label=f"{ident['name']} | T{tid} | {state}"
                    cv2.rectangle(image,(x1,y1),(x2,y2),c,2)
                    y=max(18,y1-8)
                    cv2.putText(image,label,(max(0,x1),y),0,.45,(0,0,0),4,cv2.LINE_AA)
                    cv2.putText(image,label,(max(0,x1),y),0,.45,c,1,cv2.LINE_AA)
                if shown: matched_frames+=1
                h,w=image.shape[:2]
                # A dedicated header/footer avoids obscuring people with metrics.
                canvas=cv2.copyMakeBorder(image,90,70,0,0,cv2.BORDER_CONSTANT,value=(23,25,32))
                lines=[('PERSON OF INTEREST | Face association + appearance tracking',24),
                       (f'Tracked internally: {len(tracks)} | Highlighted: {shown} | source {source_frame/fps:.2f}s',49),
                       ('Watchlist: '+', '.join(sorted(wanted))[:100],74),
                       ('Face matching '+('ON' if face_on else 'OFF (controlled tracking-only continuation)')+' | ReID '+('OFF' if args.no_reid else 'ON'),h+115),
                       ('No stale boxes during gaps. Same track return is not a verified identity metric.',h+143)]
                for text,y in lines: cv2.putText(canvas,text,(10,y),0,.46,(230,235,240),1,cv2.LINE_AA)
                if writer is None:
                    hh,ww=canvas.shape[:2]; writer=cv2.VideoWriter(str(args.output/'poi_demo.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(ww,hh))
                    if not writer.isOpened(): raise RuntimeError('Cannot open video encoder')
                writer.write(canvas); count=number
                if number%50==0: print(f'Frame {number}/{min(total,args.max_frames) if args.max_frames else total}; confirmed tracks {len(memory.known)}',flush=True)
    finally:
        if writer: writer.release()
        log.close()
        if cap: cap.release()
    result={'source':str(args.source.resolve()),'frames':count,'fps':fps,'start_frame':args.start_frame,
            'watchlist':sorted(wanted),'highlighted_frames':matched_frames,'wall_seconds':time.perf_counter()-started,
            'face_threshold':args.face_threshold,'confirmations':args.confirmations,'face_every':args.face_every,
            'reid':not args.no_reid,'max_age_frames':max_age,'face_until':args.face_until,
            'face_events':memory.events,'track_gap_returns':history.events,
            'limitations':'Track IDs are camera-local. A face label persists on a tracker ID and can be wrong after an ID switch. Gap returns are not verified occlusions. This is an offline export, not a throughput benchmark.'}
    (args.output/'summary.json').write_text(json.dumps(result,indent=2))
    print(f'Saved {count} frames; {matched_frames} frames highlight watchlisted people. See summary.json.',flush=True)

if __name__=='__main__': main()
