"""Multi-camera real-time pipeline: detection -> tracking (ReID) -> optional face recognition.

Examples:
    python main_multi_cam.py --source demo.mp4 --no-face
    python main_multi_cam.py --source cam0.mp4 --source cam1.mp4 --save-dir out --headless
    python main_multi_cam.py --config config.toml
Run `python main_multi_cam.py --help` for all options.
"""
import argparse
import tomllib
from multiprocessing import Process
from pathlib import Path

from main_single_cam_function import single_cam

DEFAULTS = {
    "source": [],
    "tracker": "boosttrack",
    "no_face": False,
    "face_db": "face_db/bgr/face_db.pt",
    "name_map": "face_db/bgr/name_map.npy",
    "threshold": 0.5,
    "width": 1280,
    "height": 720,
    "fps": 24,
    "save_dir": None,
    "headless": False,
    "detect_every": 2,
    "show_tracks": False,
    "native": False,
}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="TOML file with any of the options below (CLI flags override it)")
    p.add_argument("--source", action="append",
                   help="video file path, or 'webcam' / 'webcam:<dshow device name>'. Repeat for several cameras")
    p.add_argument("--tracker", choices=["boosttrack", "botsort"])
    p.add_argument("--no-face", action="store_true", default=None, help="skip face recognition")
    p.add_argument("--face-db", help="face embedding DB (.pt) built by add_to_db.py")
    p.add_argument("--name-map", help="name map (.npy) saved next to the face DB")
    p.add_argument("--threshold", type=float, help="cosine similarity needed to accept a face match")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--fps", type=int, help="target output FPS")
    p.add_argument("--save-dir", help="write one annotated MP4 per source into this folder")
    p.add_argument("--headless", action="store_true", default=None, help="no preview window (use with --save-dir)")
    p.add_argument("--detect-every", type=int,
                   help="run YOLO + tracker on every Nth frame, show every frame (default 2; 1 = every frame)")
    p.add_argument("--show-tracks", action="store_true", default=None,
                   help="also draw thin boxes for tracked people who have no face match yet")
    p.add_argument("--native", action="store_true", default=None,
                   help="keep each source's own resolution instead of resizing to --width x --height")
    return p


def load_settings(argv=None):
    args = build_parser().parse_args(argv)
    settings = dict(DEFAULTS)
    if args.config:
        with open(args.config, "rb") as f:
            settings.update({k.replace("-", "_"): v for k, v in tomllib.load(f).items()})
    for key, value in vars(args).items():
        if key != "config" and value is not None:
            settings[key] = value
    if not settings["source"]:
        raise SystemExit("No source given. Use --source <video file> (see --help).")
    return settings


def parse_source(spec, index):
    """Return (source, source_type, cam_id) for one --source value."""
    if spec.lower().startswith("webcam"):
        device = spec.split(":", 1)[1] if ":" in spec else "video=ACER HD User Facing"
        if not device.startswith("video="):
            device = f"video={device}"
        return device, "camera", f"webcam{index}"
    path = Path(spec)
    if not path.exists():
        raise SystemExit(f"Source not found: {spec}")
    return str(path), "vid", f"{path.stem}"


def main(argv=None):
    cfg = load_settings(argv)
    save_dir = Path(cfg["save_dir"]) if cfg["save_dir"] else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    processes, used_ids = [], set()
    for i, spec in enumerate(cfg["source"]):
        source, source_type, cam_id = parse_source(spec, i)
        if cam_id in used_ids:  # same file name in two folders: keep the outputs apart
            cam_id = f"{cam_id}_{i}"
        used_ids.add(cam_id)
        processes.append(Process(
            target=single_cam,
            kwargs=dict(
                source=source, source_type=source_type, cam_id=cam_id,
                tracker_name=cfg["tracker"], use_face=not cfg["no_face"],
                face_db_path=cfg["face_db"], name_map_path=cfg["name_map"],
                threshold=cfg["threshold"],
                save_path=(save_dir / f"{cam_id}_annotated.mp4") if save_dir else None,
                headless=cfg["headless"],
                width=0 if cfg["native"] else cfg["width"],
                height=0 if cfg["native"] else cfg["height"], fps=cfg["fps"],
                detect_every=cfg["detect_every"], show_tracks=cfg["show_tracks"],
            ),
        ))

    # One camera failing (to start, or later) does not stop the others.
    failed, started = [], []
    for spec, process in zip(cfg["source"], processes):
        try:
            process.start()
            started.append((spec, process))
        except Exception as e:
            print(f"[MAIN] could not start pipeline for {spec}: {e}")
            failed.append(spec)
    for spec, process in started:
        process.join()
        if process.exitcode != 0:
            failed.append(spec)
    if failed:
        raise SystemExit(f"[MAIN] failed source(s): {', '.join(failed)}")


if __name__ == "__main__":
    main()
