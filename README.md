# KeepTrack: identify once, keep following

A real-time, multi-process pipeline for **person detection, multi-person tracking with ReID, and
face-to-track identity association**. Built for a single camera, it can also run independent streams side
by side, each with its own processes and track IDs.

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

> **Note:** KeepTrack was originally developed as a college semester project: a single-camera, real-time
> person tracking and face recognition system. Running two independent streams was an additional experiment
> in parallel processing: both held ~23–24 fps, and latency rose from 54 ms to about 0.5 s, still
> sub-second. It was later hardened with tests and failure handling.

## What it does

- **Detection:** YOLO12n (Ultralytics) on GPU. The offline person-of-interest demo detects people.
- **Tracking:** BoostTrack / BoT-SORT via `boxmot`, with OSNet (`osnet_x0_25_msmt17`) appearance ReID.
- **Face recognition:** InsightFace `buffalo_l` embeddings, cosine-matched against a local face DB,
  then **associated to tracks** so a name sticks to a person across frames.
- **Multiple streams:** one independent pipeline (set of processes) per source — webcam or video file.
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

### The journey of a frame

1. **Capture** reads the frame and sets the pace for everything downstream.
2. **YOLO** detects people on every 2nd frame.
3. **Tracker** gives each person a Track ID.
4. **Display** draws the result at once; on the skipped frames it reuses the last boxes.
5. **Face recognition** gets a copy of the detected frame, on a side path, and matches faces to tracks.
6. **A thread inside Display** receives those matches and updates the Track ID to name table.

**Why separate processes?** Each stage is heavy, and Python's global lock would make threads take turns.
As processes they run in parallel, and if one dies the camera's pipeline shuts down cleanly.

**Why a thread inside Display?** It mostly waits for face results and shares the name table with the
drawing loop, so a thread with a lock is enough.

**Why is video never held up?** Face recognition is off the main path. A name can arrive a few frames
late and still lands on the right person, because it is attached to a Track ID, not to a frame.

## Design decisions

- **Not one straight line.** Run one after another, every frame would wait for the slowest model, and
  latency would be high. Each stage is its own process, so they work in parallel, Python's global lock
  doesn't make them take turns, and a failure shuts the camera down cleanly.
- **Speed comes with a catch.** Frames are skipped, and every queue drops old ones when a stage falls
  behind, so two stages can't assume they are looking at the same frame. Each tracked frame is therefore
  sent to face recognition together with its own boxes, and a face is never matched against boxes from a
  different moment.
- **A heavy face model without a slow video.** Face recognition uses a large model (InsightFace
  `buffalo_l`) for accuracy, in its own process off the video path. A late name still lands on the right
  person, because it is attached to a Track ID. The result is ~24 fps with 54 ms median latency on one
  stream.
- **Detect every 2nd frame, show every frame.** Skipped frames are drawn with the previous frame's boxes,
  so video stays smooth for half the detection work.
- **A thread inside Display collects the face results.** It mostly waits and shares the name table with the
  drawing loop, so a thread with a lock is enough.
- **Matching faces to bodies without IoU.** A face covers too little of a body box for IoU to be reliable,
  so each face goes to the body that contains it with the closest top edge.
- **Always show the newest frame.** If a stage falls behind, old frames are dropped, so delay does not
  build up.
- **A name needs proof.** Two matching faces give a track its name; three different ones in a row are
  needed to change it. A name showing on two people at once is marked with `?`.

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

- A face label rides on a tracker ID. If the tracker swaps two IDs in a tight crowd, the label can follow the wrong person until later face matches correct it.

## Offline audit demo

`demo_poi.py` + `render_poi_review.py` are a separate, **offline** frame-by-frame audit path
(every frame processed, per-frame CSV, used for the slowed-down identity-recovery clip in
[DEMO.md](DEMO.md)). They run serially in one process at ~7–8 fps. That is an audit tool, not the
real-time pipeline.

## Ethics

Face recognition identifies people. This project is for learning and research; use only footage you
have the right to process and faces of people who have consented to be in the database.
