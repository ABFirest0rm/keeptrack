# KeepTrack: identify once, keep following

A multi-process video analytics pipeline for **person detection, multi-object tracking with
ReID, and face-to-track identity association**, running live on several cameras at once.
Each camera gets its own set of processes and its own track IDs.

## The problem: face recognition alone is not enough

In real footage, the face is usually the weakest signal you have:

- **It is small.** A camera covering a room or a doorway gives each face only a few pixels.
- **It turns away.** A new head angle can look like a different face to the model, or show no face at all.
- **It gets blocked.** People walk in front of each other, and crowds make that constant.

A system that only recognises faces loses the person every time this happens. A tracker alone can follow
them, but has no idea who they are. **KeepTrack combines the two:** the face says who, the track says
where. Once a face is matched, the name is attached to that person's track, so they stay identified when
their face is turned, unreadable or out of sight, for as long as the tracker holds them.

![One camera processed live: tracked people, face-matched names, FPS and latency](docs/media/live_demo.gif)

**Recorded from the live pipeline.** One ChokePoint camera on an RTX 4060 Laptop GPU:
**~24 fps** at 720p with **54 ms median capture-to-display latency**.
[Full-resolution clip](docs/media/live_demo.mp4).

## Following one person through occlusion

**Who we are looking for:** `ID0030`, known to the pipeline only from two enrolment photos.

<img src="docs/media/target_database_photo.jpg" alt="Enrolment photo of ID0030 from the face database" width="160">

**Lose the face, keep the person.** Two IDs work together. **Track ID** follows the body, and
**Face ID** is who the face database says it is. The face only has to be matched occasionally: two
agreeing matches link a Face ID to a Track ID, and from then on the name travels with the track.
BoostTrack holds that track with Kalman motion prediction and OSNet appearance features, so a turned
head, a tiny face in a crowd or someone walking in front does not cost the identity.

**Slowed down, caption by caption**

![Slowed down: identified, not detected, reacquired with the same Track ID, face matched again](docs/media/occlusion_story.gif)

| 1. Identified | 2. Not detected | 3. Reacquired, same Track ID |
| --- | --- | --- |
| ![Face match links ID0030 to Track ID 10](docs/media/story_1_identified.jpg) | ![Behind another person, no box this frame](docs/media/story_2_not_detected.jpg) | ![Back as Track ID 10; face not matched, name kept](docs/media/story_3_reacquired.jpg) |

**The same moment at real speed**

![Real speed: the person with ID0030 is identified, lost behind another person and reacquired](docs/media/target_normal.gif)

How these were made: the console layout (side panel and captions) is a visualisation rendered from that
run; the live pipeline draws the simpler view shown in the first GIF. Body boxes, Track IDs and the point where the Face ID was assigned come from the
live pipeline's logs. Face boxes were added afterwards by running the same face model on every frame,
so they are denser than what the live pipeline sampled. The captions and the matched / not matched
labels follow the live pipeline.

In the live clip at the top, `T10` is Track ID 10 and `ID0030` is a Face ID. **Green** = face recognised
in the last second, **amber** = remembered, **grey** = not recognised yet, **red `?`** = same Face ID on
two boxes.

ChokePoint © 2011 NICTA. Modified: annotations added, footage cropped and tinted, enrolment photo rotated and cropped. [Original licence](docs/media/CHOKEPOINT_SOURCE_AND_LICENSE.html) · [Wong et al., 2011](https://doi.org/10.1109/CVPRW.2011.5981881)

## Performance (measured, RTX 4060 Laptop 8 GB + i7-14700HX, face recognition on)

| Setup | Shown fps per stream | Detected + tracked fps per stream | Median latency |
| --- | --- | --- | --- |
| 1 stream (recorded file), 1280×720 | 24.5 (target 24) | every 2nd frame | 54 ms |
| 2 streams (recorded files), 1280×720 | ~23–24 (target 24) | every 2nd frame | ~0.5 s |

"Shown fps" counts every frame the display shows, including the in-between frames where the last
boxes are held. "Detected + tracked" counts frames that actually go through YOLO + BoostTrack/OSNet.
Latency is the time from a frame being captured to it being shown, with all stages in between.
Display fps is counted at the display process. Per-second numbers are printed as `[STATS]` lines.
Every saved run writes `*.frames.csv` with per-frame wall-clock times and latency, and `*.tracks.csv`
with every drawn box.

## What it does

- **Detection:** YOLO12n (Ultralytics) on GPU. The offline person-of-interest demo detects people.
- **Tracking:** BoostTrack / BoT-SORT via `boxmot`, with OSNet (`osnet_x0_25_msmt17`) appearance ReID.
- **Face recognition:** InsightFace `buffalo_l` embeddings, cosine-matched against a local face DB,
  then **associated to tracks** so a name sticks to a person across frames.
- **Multi-camera:** one independent pipeline (set of processes) per source — webcam or video file.
- **Monitoring:** per-camera CPU and RAM, plus GPU load and memory, via `psutil` + NVML.

## Architecture

```
            per camera (one set of processes each)
 ┌─────────┐   q   ┌──────┐   q   ┌─────────┐   q   ┌─────────┐
 │ Capture │ ────▶ │ YOLO │ ────▶ │ Tracker │ ────▶ │ Display │
 │ (PyAV)  │       │      │       │ + ReID  │       │         │
 └─────────┘       └──────┘       └─────────┘       └──┬───▲──┘
                                                      q │   │ q
                                                   ┌────▼───┴────┐
                                                   │  Face rec + │
                                                   │ track match │
                                                   └─────────────┘
```

## Design decisions

- **Bounded queues with drop-oldest** (`frame_skip_fun.safe_put_to_queue`): under load the pipeline
  sheds stale frames instead of accumulating latency — for live video, a fresh frame beats a complete backlog.
- **Frame skipping, but every frame is shown.** YOLO and the tracker run on every 2nd frame
  (`--detect-every 2`). On the frames in between, the display redraws the last tracker boxes, so the
  video stays smooth at full rate. Face recognition runs asynchronously in its own process on the latest frame with tracks.
  Its results update the `track_id → identity` map, so face rec never blocks the video.
- **Producer-paced, not consumer-paced.** Capture paces frames to the target fps (files replay at 1×
  speed, decimated like a live camera). The display shows each frame as soon as it arrives. An earlier
  display-side `sleep` held the consumer at the same rate as the producer, so any jitter left a
  permanently full queue, so the display no longer sleeps.
- **Several tracks can share one identity, confirmed by repeated matches.** A track is named after two
  agreeing face matches and renamed only after three contradicting ones in a row; earlier tracks keep
  the name, which is robust to tracker ID changes. A name on two visible boxes is marked uncertain.
  The first name arrives a little later in exchange for a stable one.
- **Face↔track association** (`match_fbbox_to_tbbox_fn.py`): vectorized containment mask (faces inside
  person boxes), nearest-top-edge selection, and conflict resolution when two faces claim one track.
- **Process-per-stage** (not threads) to sidestep the GIL for CPU-heavy stages.


## Running

Tested on Windows 11 with Python 3.12 and an NVIDIA GPU (RTX 4060 Laptop, 8 GB).

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv pip install --python .venv/Scripts/python.exe --reinstall-package onnxruntime-gpu onnxruntime-gpu==1.23.2

# tracking only, on any video (press q to quit)
.\.venv\Scripts\python.exe -B main_multi_cam.py --source path/to/video.mp4 --no-face --show-tracks

# with names: enrol one folder of photos per person, then run
.\.venv\Scripts\python.exe -B build_face_db.py path/to/people --out-dir face_db/bgr
.\.venv\Scripts\python.exe -B main_multi_cam.py --source path/to/video.mp4 --show-tracks

# webcam plus a video file (list camera names: ffmpeg -list_devices true -f dshow -i dummy)
.\.venv\Scripts\python.exe -B main_multi_cam.py --source "webcam:<device name>" --source path/to/video.mp4

# record a run and turn it into a clip with FPS and latency on screen
.\.venv\Scripts\python.exe -B main_multi_cam.py --source cam1.mp4 --native --show-tracks --headless --save-dir out/live_run
.\.venv\Scripts\python.exe -B make_demo_video.py --run out/live_run --out out/live_demo.mp4 --gif out/live_demo.gif
```

Useful flags: `--detect-every N`, `--native` (keep the source resolution), `--show-tracks`,
`--no-face`, `--tracker botsort`, `--fps`.

The live CLI accepts repeated `--source` flags and a TOML file such as
[config.example.toml](config.example.toml). Use `--face-db` and `--name-map` to set gallery
paths or use the config file. `build_face_db.py` enrolls a folder of `person_name/*.jpg`.
See [DEMO.md](DEMO.md) for environment setup, model and data inputs, and reproducible offline export.

## Known issues

- Live queues are drop-oldest by design: under overload, stale frames are dropped instead of building up latency.
- A face label rides on a tracker ID. If the tracker swaps two IDs in a tight crowd, the label can follow the wrong person until later face matches correct it.

## Roadmap

- [ ] Reduce two-stream latency (~0.5 s measured)
- [x] Config file + CLI (`--source`, `--tracker`, `--no-face`)
- [x] Per-stream fps + latency logging (`[STATS]`, `*.frames.csv`) and measured table
- [ ] Share one face-recognition / ReID GPU worker across cameras to scale to more cameras
- [ ] Cross-camera identity hand-off (the same person under one global ID)
- [x] Clean shutdown when a worker fails
- [ ] Structured logging
- [x] Local demo GIF and architecture diagram

## Offline audit demo

`demo_poi.py` + `render_poi_review.py` are a separate, **offline** frame-by-frame audit path
(every frame processed, per-frame CSV, used for the slowed-down identity-recovery clip in
[DEMO.md](DEMO.md)). They run serially in one process at ~7–8 fps. That is an audit tool, not the
real-time pipeline.

## Ethics

Face recognition identifies people. This project is for learning and research; use only footage you
have the right to process and faces of people who have consented to be in the database.
