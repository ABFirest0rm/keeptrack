"""Render recorded POI inference without rerunning models or changing identities.
Reads every frame's actual tracker output. Never interpolates boxes across gaps.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--poi',action='append',required=True)
    p.add_argument('--start',type=int,default=1,help='One-based source frame')
    p.add_argument('--end',type=int,default=0)
    p.add_argument('--slow',type=int,default=1,help='Explicit slow-motion factor')
    a=p.parse_args()
    if a.output.exists(): p.error('Output exists; choose a new directory')
    if a.start<1 or a.slow<1: p.error('Invalid start or slowdown')
    summary=json.loads((a.run/'summary.json').read_text())
    rows=defaultdict(list)
    with (a.run/'tracks.csv').open() as f:
        for row in csv.DictReader(f): rows[int(row['source_frame'])].append(row)
    source=Path(summary['source']); wanted=set(a.poi); fps=summary['fps']
    start=max(a.start,summary['start_frame']+1); end=a.end or summary['start_frame']+summary['frames']
    end=min(end,summary['start_frame']+summary['frames'])
    if start>end: p.error('Empty frame range')
    cap=None
    if source.is_dir(): images=sorted(source.glob('*.jpg'))
    else: cap=cv2.VideoCapture(str(source)); cap.set(cv2.CAP_PROP_POS_FRAMES,start-1)
    gaps={(g['frame'],g['id']):g for g in summary['track_gap_returns']}
    returns={}; previous_identity_track={}; transitions=[]; recovered={}
    a.output.mkdir(parents=True)
    writer=None; count=0; snapshots=[]
    try:
        for frame_number in range(start,end+1):
            if cap is None: frame=cv2.imread(str(images[frame_number-1]))
            else:
                ok,frame=cap.read()
                if not ok: raise RuntimeError('Unexpected video end')
            if frame is None: raise RuntimeError('Cannot read frame')
            image=frame.copy(); shown=0; status=[]
            for r in rows[frame_number]:
                identity=r['identity']; tid=int(r['track_id'])
                if identity not in wanted: continue
                shown+=1
                lastface=int(r['face_last_frame']); face_age=frame_number-lastface
                label='FACE MATCH' if face_age<summary['face_every'] else 'TRACK MEMORY'
                old=previous_identity_track.get(identity)
                if old is not None and old!=tid:
                    recovered[identity]=(frame_number+int(2*fps),old,tid)
                    transitions.append({'frame':frame_number,'identity':identity,'previous_track':old,'new_track':tid,'type':'face_label_on_different_track'})
                previous_identity_track[identity]=tid
                if (frame_number,tid) in gaps:
                    gap=gaps[(frame_number,tid)]; returns[tid]=(frame_number+int(fps),gap['missing_seconds'])
                if tid in returns and frame_number<returns[tid][0]: label=f'IDENTITY RECOVERED | track memory | gap {returns[tid][1]:.2f}s'
                if identity in recovered and frame_number<=recovered[identity][0]:
                    _,old_tid,new_tid=recovered[identity]
                    label=f'FACE RE-IDENTIFIED | T{old_tid} -> T{new_tid}'
                b=tuple(map(int,[float(r[k]) for k in ['x1','y1','x2','y2']]))
                c=tuple(100+x%155 for x in hashlib.sha256(identity.encode()).digest()[:3])
                cv2.rectangle(image,b[:2],b[2:],c,2)
                line=f'{identity} / T{tid}'
                x=max(0,min(b[0],image.shape[1]-190)); y=max(20,b[1]-8)
                cv2.putText(image,line,(x,y),0,.62,(0,0,0),4,cv2.LINE_AA)
                cv2.putText(image,line,(x,y),0,.62,c,2,cv2.LINE_AA)
                status.append(f'{identity} / T{tid}: {label}')
            h,w=image.shape[:2]
            canvas=cv2.copyMakeBorder(image,84,126,0,0,cv2.BORDER_CONSTANT,value=(22,24,30))
            title='WATCHLIST DEMO | track everyone, highlight selected identities'
            texts=[(title,24),(f"Source {(frame_number-1)/fps:.2f}s | Frame {frame_number} | Playback {1/a.slow:.2f}x",49),
                   (f'Internal tracks: {len(rows[frame_number])} | Highlighted: {shown} | '+', '.join(sorted(wanted)),73)]
            for i,st in enumerate(status[:3]): texts.append((st,h+108+i*23))
            if not status: texts.append(('Watchlisted person not visible: no box drawn; identity map retained.',h+108))
            texts.append(('ChokePoint / NICTA (2011) | Modified: annotations added',h+185))
            texts.append(('Face labels follow track IDs; recovery correctness requires review.',h+204))
            for text,y in texts: cv2.putText(canvas,text,(10,y),0,.46,(230,235,240),1,cv2.LINE_AA)
            if writer is None:
                hh,ww=canvas.shape[:2]; writer=cv2.VideoWriter(str(a.output/'watchlist.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps/a.slow,(ww,hh))
                if not writer.isOpened(): raise RuntimeError('Video encoder failed')
            writer.write(canvas); count+=1
            if frame_number in np.linspace(start,end,6).astype(int):
                small=cv2.resize(canvas,(400,405)); snapshots.append(small)
    finally:
        if writer: writer.release()
        if cap: cap.release()
    if len(snapshots)==6: cv2.imwrite(str(a.output/'contact.jpg'),np.vstack([np.hstack(snapshots[:3]),np.hstack(snapshots[3:])]))
    (a.output/'render.json').write_text(json.dumps({'inference_run':str(a.run.resolve()),'watchlist':a.poi,'start':start,'end':end,'frames':count,'playback_speed':1/a.slow,'transitions':transitions,'note':'Presentation-only render of recorded inference. No manual identity assignments, interpolated boxes or altered inference.'},indent=2))
    print(f'Saved {count} frames to {a.output}',flush=True)

if __name__=='__main__': main()
