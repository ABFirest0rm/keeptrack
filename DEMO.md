# Person-of-interest demo

YOLO and BoostTrack/OSNet track the people in the scene. InsightFace matches an enrolled face,
and face-to-body association binds the gallery ID to a camera-local track. The renderer draws only
the selected ID’s body box. When the same track ID returns after a gap, the saved binding supplies
the label.

## Included media

[Review GIF](docs/media/demo.gif), [four-frame evidence strip](docs/media/recovery.jpg) and [recorded audit excerpt](docs/media/evidence.json).
The GIF runs at one-third speed and holds the recovery frame briefly. The live demo shown in the
[README](README.md) comes from the real-time pipeline; this page covers the offline audit path.

## Camera 2 evidence

The GIF follows ChokePoint `P2E_S5_C2.1`, source frames 686–745 inclusive. The original has 806
frames at 30 FPS and 800×600 pixels. Frame numbers below are one-based. Source image filenames are
zero-based. Source time for a frame is `(frame - 1) / 30`.

| Frame | Recorded evidence |
| --- | --- |
| 686 (22.83 s) | The audit logs `face_confirmed` for `ID0023` on `T62`, score 0.5552. |
| 706–715 | Frame 706 is the last accepted face match before the gap. The body box continues through 715. |
| 716–726 | Eleven consecutive frames have no `T62` row, while each has two rows for other tracks. The gap lasts 0.367 s. |
| 727 (24.20 s) | `T62` returns with `ID0023` and `face_last_frame=706`. |
| 731, 736 | The audit CSV shows face timestamps refreshing after the return. |
| 771 | A separate face match assigns `ID0023` to a new track, `T63`, beyond the GIF. |

The person in front partly obscures the tracked person. Visual review follows the same person across
the gap, and ground-truth identity for the system assignment remains unverified. The event demonstrates
camera-local track memory. Establishing an appearance-ReID advantage or continuity across cameras
would require separate evidence. The camera 3 discovery run processed all 806 frames and its longest
recorded return with a retained identity was four frames (0.13 s).

## Windows quickstart

Playback of the included GIF and reading the evidence require only the repository files. Running
inference and rebuilding the render require the following separate inputs.

- Python 3.12, uv, FFmpeg, and a compatible NVIDIA GPU and driver for the CUDA setup below.
- `yolo12n.pt` and `osnet_x0_25_msmt17.pt` in the repository root. Supply the InsightFace `buffalo_l` model pack through InsightFace setup or place it in `%USERPROFILE%/.insightface/models/buffalo_l`.
- The ChokePoint sequence. Extract `P2E_S5.tar.xz`, then its nested `P2E_S5_C2.tar.xz`. Point `$frames` at the extracted `P2E_S5_C2.1` directory directly containing the JPGs. [Dataset deposit](https://zenodo.org/records/815657)
- Gallery enrollment photos. For this run, extract `Still.tar.xz` and arrange its `Neutral/ID*.JPG` and `Smile/ID*.JPG` files as `IDxxxx/Neutral.jpg` and `IDxxxx/Smile.jpg`. The setup below builds the gallery from those 58 images. You can supply an existing compatible gallery with `--gallery`, or supply your own authorized footage and matching enrollment photos.

Run these commands from the repository root in PowerShell.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe 'torch==2.11.0' 'torchvision==0.26.0' --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv pip install --python .venv/Scripts/python.exe --reinstall-package onnxruntime-gpu 'onnxruntime-gpu==1.23.2'

.\.venv\Scripts\python.exe -B -m unittest test_demo_regressions test_pipeline_shutdown -v

$frames = 'C:\data\chokepoint\P2E_S5_C2.1'
$still = 'C:\data\chokepoint\still'
$enroll = New-Item -ItemType Directory -Path out/enroll
foreach ($expression in 'Neutral', 'Smile') {
  Get-ChildItem (Join-Path $still $expression) -Filter 'ID*.JPG' | ForEach-Object {
    $folder = New-Item -ItemType Directory -Force -Path (Join-Path $enroll.FullName $_.BaseName)
    Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $folder.FullName "$expression.jpg")
  }
}

.\.venv\Scripts\python.exe -B build_face_db.py $enroll.FullName --out-dir face_db/bgr
.\.venv\Scripts\python.exe -B demo_poi.py --source "$frames" --fps 30 --output out/my_audit
.\.venv\Scripts\python.exe -B render_poi_review.py --run out/my_audit --output out/my_review --poi ID0023 --start 686 --end 745 --slow 3
```

InsightFace pulls in the CPU ONNX Runtime package as a dependency. The reinstall step puts the GPU
runtime last so the shared Python module exposes CUDA. Choose unused output directories for the
audit and review on reruns. `demo_poi.py` writes a full-sequence MP4, `tracks.csv`, and `summary.json`.
The renderer reads the audit and its source path, writes `watchlist.mp4`, and keeps the original
order of the 60 frames. Use the IDs and frames from your audit if the model or dependency versions
yield different assignments.

To export a GIF from the standard renderer, use the FFmpeg palette settings below. The README GIF
adds custom captions and a labeled hold after rendering.

```powershell
ffmpeg -i out/my_review/watchlist.mp4 -filter_complex "[0:v]fps=10,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=80:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" -loop 0 out/my_review/review.gif
```

To render directly from the local audit used for the README, replace `out/my_audit` in the render
command with `out/poi_camera2_audit`. That audit and its original footage are local inputs. The
repository includes a compact excerpt of the recorded rows and confirmation event.

## Scope of the offline audit

- A tracker can switch IDs under heavy overlap, and a stored identity then follows that track until face evidence corrects it.
- Face threshold 0.5 and two confirmations are demo settings, not calibrated accuracy figures.
- Body ReID works within the track's lifetime (2 seconds by default offline). A new track regains the person ID through a new face match.
- Each camera has its own IDs; there is no cross-camera identity association.
- The offline path processes every frame. The live pipeline detects every 2nd frame by default (`--detect-every`).

## Attribution and use

ChokePoint official page and licence: https://arma.sourceforge.net/chokepoint/

Copyright (C) 2011 NICTA. Cite Y. Wong, S. Chen, S. Mau, C. Sanderson and B.C. Lovell, *Patch-based Probabilistic Image Quality Assessment for Face Selection and Improved Video-based Face Recognition*, IEEE Biometrics Workshop / CVPR Workshops, 2011, pp. 81-88. https://doi.org/10.1109/CVPRW.2011.5981881

The dataset is for non-commercial research/personal experimentation. These are local research demos, not a blanket permission for commercial reuse. Retain the [original licence notice](docs/media/CHOKEPOINT_SOURCE_AND_LICENSE.html), NICTA attribution, Wong et al. citation and prominent modification notice with derivatives. Confirm that the intended public use fits the original terms before publication. The [dataset deposit](https://zenodo.org/records/815657) supplies the source archives. The videos prominently identify added annotations; slow-motion exports also show playback speed. Source IDs are dataset pseudonyms, not real names.

TUD-Stadtmitte comes from the official MOT15 training archive: https://motchallenge.net/data/2DMOT2015.zip . `fetch_demo_sequence.py` uses HTTP ranges to retrieve just a selected sequence (about 15 MB transferred for this one), rather than the whole 1.3 GB archive.
