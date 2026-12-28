"""Standalone webcam demo: face ID + body ReID, with every ID shown on screen.

    .venv\\Scripts\\python demo_reid_me.py --photos path/to/photos --name "Your Name"

Two different IDs are shown so ReID can be told apart from detection/tracking:
  track  - issued by the tracker (BoostTrack). Changes after you have been gone a while.
  PERSON - kept by this script. A new track is matched against stored OSNet body
           embeddings (BODY-REID) or the face database (FACE), so it survives.

Keys: f = face recognition on/off, r = forget everyone, q = quit.
"""
import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch  # before onnxruntime, so its CUDA DLLs are loaded
import cv2
from ultralytics import YOLO

from get_models_transforms import get_face_rec_model, get_tracker

ROOT = Path(__file__).resolve().parent
DECIDE_AFTER = 8      # frames of a new track to look at before deciding who it is
GALLERY_SIZE = 60     # body embeddings remembered per person
PANEL = 460
FONT = cv2.FONT_HERSHEY_SIMPLEX
LOG = ROOT / "out" / f"reid_me_{time.strftime('%Y%m%d_%H%M%S')}.log"  # gitignored


def to_file(line):
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_face_db(folder, name, model, out):
    embeddings = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        faces = model.get(image) if image is not None else []
        if not faces:
            print(f"[DB] no face found, skipped: {path.name}")
            continue
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        embeddings.append(face.normed_embedding)
        print(f"[DB] added: {path.name}")
    if not embeddings:
        raise SystemExit(f"No usable face photos in {folder}")
    db = np.stack(embeddings).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, embeddings=db, name=name)  # face_db/ is gitignored (biometric data)
    print(f"[DB] {len(db)} face(s) for {name} saved to {out}")
    return db


class Identities:
    """Persistent person IDs on top of short-lived tracker IDs."""

    def __init__(self, threshold):
        self.threshold = threshold
        self.events = deque(maxlen=9)
        self.reset()

    def reset(self):
        self.people, self.of_track, self.pending, self.next_id = {}, {}, {}, 1

    def log(self, text):
        line = f"{time.strftime('%H:%M:%S')} {text}"
        self.events.appendleft(line)
        print(line)
        to_file(line)

    def similarity(self, pid, feature):
        gallery = self.people[pid]["gallery"]
        return float(np.max(np.stack(gallery) @ feature)) if gallery else 0.0

    def resolve(self, track, feature, active):
        """Return the person ID for a track, or None while still deciding."""
        if track in self.of_track:
            return self.of_track[track]
        seen = self.pending.setdefault(track, [])
        seen.append(feature)
        if len(seen) < DECIDE_AFTER:
            return None
        del self.pending[track]
        query = np.mean(seen, axis=0)
        query /= np.linalg.norm(query)
        # Someone already on screen cannot also be this new track.
        scores = {pid: self.similarity(pid, query) for pid in self.people if pid not in active}
        best = max(scores, key=scores.get, default=None)
        if best is not None and scores[best] >= self.threshold:
            pid = best
            person = self.people[pid]
            gone = time.time() - person["last_seen"]
            person["how"] = f"BODY-REID {scores[pid]:.2f}"
            self.log(f"track {track} = PERSON {pid} by BODY-REID {scores[pid]:.2f} (gone {gone:.1f}s)")
        else:
            pid, self.next_id = self.next_id, self.next_id + 1
            self.people[pid] = dict(gallery=deque(seen, maxlen=GALLERY_SIZE), name=None, how="NEW",
                                    tracks=[], last_seen=time.time(), face=0.0, face_at=0.0)
            closest = f", closest body {scores[best]:.2f}" if best is not None else ""
            self.log(f"track {track} = NEW PERSON {pid}{closest}")
        self.of_track[track] = pid
        self.people[pid]["tracks"].append(track)
        return pid

    def face_match(self, track, name, score, active):
        """Name the person on this track; fall back to face to rejoin an earlier ID."""
        pid = self.of_track.get(track)
        if pid is None:
            return
        person = self.people[pid]
        if person["name"] is None:
            old = next((i for i, p in self.people.items()
                        if i != pid and p["name"] == name and i not in active), None)
            if old is not None:
                # Body match missed (e.g. different view or clothes) but the face matches.
                target = self.people[old]
                target["gallery"].extend(person["gallery"])
                target["tracks"].extend(person["tracks"])
                for t in person["tracks"]:
                    self.of_track[t] = old
                del self.people[pid]
                active.discard(pid)
                active.add(old)
                target["how"] = f"FACE {score:.2f}"
                self.log(f"track {track} = PERSON {old} by FACE {score:.2f} (was temp {pid})")
                person = target
            else:
                person["name"] = name
                self.log(f"PERSON {self.of_track[track]} named {name} by face {score:.2f}")
        if person["name"] == name:
            person["face"], person["face_at"] = score, time.time()


def text(img, value, x, y, color=(255, 255, 255), scale=0.5):
    cv2.putText(img, value, (x, y), FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, value, (x, y), FONT, scale, color, 1, cv2.LINE_AA)


def draw_panel(frame, ids, active, fps, face_on, face_threshold):
    panel = np.zeros((frame.shape[0], PANEL, 3), np.uint8)
    text(panel, f"FPS {fps:.1f}   face {'ON' if face_on else 'OFF'} (f)   r reset   q quit", 10, 22)
    text(panel, f"body thr {ids.threshold:.2f}   face thr {face_threshold:.2f}", 10, 42, (180, 180, 180))
    y = 74
    text(panel, "PEOPLE", 10, y, (0, 255, 255), 0.6)
    for pid, p in list(ids.people.items())[-8:]:
        y += 22
        state = "VISIBLE" if pid in active else f"gone {time.time() - p['last_seen']:.0f}s"
        text(panel, f"{pid}: {p['name'] or 'unknown'} | {state} | tracks {p['tracks'][-5:]}", 10, y,
             (0, 255, 0) if pid in active else (150, 150, 150), 0.45)
    y += 34
    text(panel, "EVENTS (newest first)", 10, y, (0, 255, 255), 0.6)
    for line in ids.events:
        y += 20
        text(panel, line, 10, y, scale=0.38)
    return np.hstack((frame, panel))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", required=True, help="folder with a few photos of one person")
    ap.add_argument("--name", required=True, help="label to show for that person")
    ap.add_argument("--source", default="0", help="webcam index, or a video file")
    ap.add_argument("--face-threshold", type=float, default=0.45)
    ap.add_argument("--reid-threshold", type=float, default=0.65)
    ap.add_argument("--build-only", action="store_true", help="build the face DB and exit")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    face_model = get_face_rec_model()
    db = build_face_db(args.photos, args.name, face_model, ROOT / "face_db" / "me" / "me.npz")
    if args.build_only:
        return

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    detector = YOLO(str(ROOT / "yolo12n.pt"))
    tracker = get_tracker("boosttrack", torch.device(device))
    ids = Identities(args.reid_threshold)

    webcam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source), cv2.CAP_DSHOW) if webcam else cv2.VideoCapture(args.source)
    if webcam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source {args.source} (is another app using the camera?)")

    face_on, count, fps, last = True, 0, 0.0, time.time()
    logged = 0.0
    print(f"[LOG] {LOG}")
    to_file(f"start source={args.source} face_thr={args.face_threshold} body_thr={args.reid_threshold}")
    try:
        while not args.max_frames or count < args.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1

            found = detector.predict(frame, classes=[0], conf=0.5, device=device, verbose=False)[0].boxes
            dets = np.column_stack((found.xyxy.cpu().numpy(), found.conf.cpu().numpy(),
                                    found.cls.cpu().numpy())).astype(np.float32)
            rows = tracker.update(dets.copy(), frame)
            boxes = {int(r[4]): np.clip(r[:4], 0, [frame.shape[1], frame.shape[0]] * 2) for r in rows}
            boxes = {t: b for t, b in boxes.items() if b[2] - b[0] > 8 and b[3] - b[1] > 8}

            features = {}
            if boxes:
                features = dict(zip(boxes, tracker.reid_model.get_features(np.stack(list(boxes.values())), frame)))
            active = {ids.of_track[t] for t in boxes if t in ids.of_track}
            for track, feature in features.items():
                pid = ids.resolve(track, feature, active)
                if pid is not None:
                    active.add(pid)

            faces = face_model.get(frame) if face_on else []
            for face in faces:
                score = float(np.max(db @ face.normed_embedding))
                cx, cy = (face.bbox[0] + face.bbox[2]) / 2, (face.bbox[1] + face.bbox[3]) / 2
                inside = [t for t, b in boxes.items() if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
                matched = score >= args.face_threshold
                x1, y1, x2, y2 = face.bbox.astype(int)
                color = (0, 255, 0) if matched else (0, 165, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
                text(frame, f"face {score:.2f}", x1, y2 + 16, color)
                # Skip ambiguous cases where a face sits inside two person boxes.
                if matched and len(inside) == 1:
                    ids.face_match(inside[0], args.name, score, active)

            for track, box in boxes.items():
                x1, y1, x2, y2 = box.astype(int)
                pid = ids.of_track.get(track)
                if pid is None:
                    color, lines = (0, 255, 255), [f"track {track} | deciding..."]
                else:
                    person = ids.people[pid]
                    similarity = ids.similarity(pid, features[track])
                    live_face = time.time() - person["face_at"] < 0.5
                    color = (0, 255, 0) if person["name"] else (255, 160, 0)
                    face_state = (f"face match {person['face']:.2f} (live)" if live_face
                                  else "face not seen: name held" if person["name"] else "face: no match yet")
                    lines = [f"PERSON {pid} | track {track} | {person['name'] or 'unknown'}",
                             f"got ID via: {person['how']}",
                             f"body similarity now: {similarity:.2f}",
                             face_state]
                    person["last_seen"] = time.time()
                    # Learn new views, but not from boxes overlapping another person.
                    overlapped = any(t != track and min(x2, b[2]) > max(x1, b[0]) and min(y2, b[3]) > max(y1, b[1])
                                     for t, b in boxes.items())
                    if count % 5 == 0 and not overlapped and similarity >= ids.threshold:
                        person["gallery"].append(features[track])
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                for i, line in enumerate(lines):
                    text(frame, line, x1 + 6, y1 + 22 + i * 22, color, 0.55)

            now = time.time()
            if now - logged >= 1:  # one status line a second, for checking a run afterwards
                logged = now
                status = [f"track {t} person {ids.of_track[t]} body {ids.similarity(ids.of_track[t], features[t]):.2f}"
                          for t in boxes if t in ids.of_track]
                scores = [round(float(np.max(db @ f.normed_embedding)), 2) for f in faces]
                to_file(f"{time.strftime('%H:%M:%S')} status face_on={face_on} faces={scores} {status}")
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-3)
            last = now
            view = draw_panel(frame, ids, active, fps, face_on, args.face_threshold)
            if args.headless:
                continue
            cv2.imshow("ReID demo", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty("ReID demo", cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("f"):
                face_on = not face_on
                ids.log(f"face recognition {'ON' if face_on else 'OFF'}")
            if key == ord("r"):
                ids.reset()
                ids.log("forgot everyone")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f"[DONE] {count} frames, {len(ids.people)} person ID(s), last FPS {fps:.1f}")


if __name__ == "__main__":
    main()
