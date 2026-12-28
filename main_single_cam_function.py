from multiprocessing import Process, Queue, Value, Lock
from time import sleep
from capture import capture_video
from face_rec_match_bbox_worker import face_rec_match_bbox_worker
from yolo_worker import yolo_worker
from tracker_worker import tracker_worker
from display_worker import display_worker
from pathlib import Path
from ctypes import c_bool
import psutil
import pynvml
import logging
from threading import Thread


JOIN_TIMEOUT = 10  # seconds a worker gets to stop before it is terminated


def _shutdown(cam_id, processes, stop_flags):
    """Stop, and always join, every worker that was actually started."""
    for flag in stop_flags:
        flag.value = True
    for p in processes:
        if p.pid is None:  # never started
            continue
        p.join(timeout=JOIN_TIMEOUT)
        if p.is_alive():
            print(f"[MAIN] [{cam_id}] {p.name} did not stop in time, terminating")
            p.terminate()
            p.join(timeout=JOIN_TIMEOUT)
            if p.is_alive():
                p.kill()
                p.join()


def single_cam(source, source_type, cam_id,
               tracker_name='boosttrack', use_face=True,
               face_db_path=None, name_map_path=None, threshold=0.5,
               save_path=None, headless=False,
               width=1280, height=720, fps=24,
               detect_every=2, show_tracks=False,
               ):
    # width/height of 0 or None = keep the source's native resolution
    width = width or None
    height = height or None

    cap_to_yolo_q = Queue(maxsize=10)
    yolo_to_tracker_q = Queue(maxsize=10)
    tracker_to_display_q = Queue(maxsize=10)

    display_to_face_rec_queue = Queue(maxsize=10)
    face_rec_to_display_q = Queue(maxsize=10)


    capture_stop = Value(c_bool, False)
    yolo_stop = Value(c_bool, False)
    display_stop = Value(c_bool, False)
    track_stop = Value(c_bool, False)
    face_rec_stop = Value(c_bool, False)
    track_reset = Value(c_bool, False)

    ready = Value('i', 0)  # incremented by each model-loading stage once it is ready
    all_stop_flags = (capture_stop, yolo_stop, display_stop, track_stop, face_rec_stop, track_reset)

    face_db_save_path = Path(face_db_path) if face_db_path else None
    name_map_save_path = Path(name_map_path) if name_map_path else None
    use_face = bool(use_face and face_db_save_path and name_map_save_path
                    and face_db_save_path.exists() and name_map_save_path.exists())
    if not use_face:
        print(f"[MAIN] [{cam_id}] Face recognition OFF (disabled, or face DB / name map not found)")

    # face_db, name_map = load_data(face_db_save_path, name_map_save_path)

    capture_process = Process(
        target=capture_video,
        kwargs={
            'source': source,
            'cap_to_yolo_q': cap_to_yolo_q,
            'capture_stop': capture_stop,
            'cam_id': cam_id,
            'source_type': source_type,
            'output_fps': fps,
            'width': width,
            'height': height,
            'ready': ready,
            'n_ready': 2 + (1 if use_face else 0)
        }
    )

    yolo_process = Process(
        target=yolo_worker,
        kwargs={
            'cap_to_yolo_q': cap_to_yolo_q,
            'yolo_to_tracker_q': yolo_to_tracker_q,
            'yolo_stop': yolo_stop,
            'width': width,
            'height': height,
            'ready': ready,
            'detect_every': detect_every
        }
    )

    tracker_process = Process(
        target=tracker_worker,
        kwargs={
            'yolo_to_tracker_q': yolo_to_tracker_q,
            'tracker_to_display_q': tracker_to_display_q,
            'track_stop': track_stop,
            'track_reset': track_reset,
            'tracker_name': tracker_name,
            'ready': ready,
        }
    )

    face_rec_match_bbox_process = Process(
        target=face_rec_match_bbox_worker,
        kwargs={
            'display_to_face_rec_queue': display_to_face_rec_queue,
            'face_rec_to_display_q': face_rec_to_display_q,
            'face_db_save_path': face_db_save_path,
            'name_map_save_path': name_map_save_path,
            'face_rec_stop': face_rec_stop,
            'threshold': threshold,
            'ready': ready
        }
    )

    display_process = Process(
        target=display_worker,
        kwargs={
            'tracker_to_display_q': tracker_to_display_q,
            'display_to_face_rec_queue': display_to_face_rec_queue,
            'face_rec_to_display_q': face_rec_to_display_q,
            'display_stop': display_stop,
            'track_reset': track_reset,
            'cam_id': cam_id,
            'output_fps': fps,
            'save_path': save_path,
            'headless': headless,
            'use_face': use_face,
            'show_tracks': show_tracks
        }
    )

    child_processes = [capture_process, yolo_process, tracker_process, display_process]
    if use_face:
        child_processes.insert(3, face_rec_match_bbox_process)

    failure = None
    try:
        # Start all processes
        for p in child_processes:
            p.start()


        print("[MAIN] Workers started")

        psutil_processes = []
        for p in child_processes:
            try:
                psutil_processes.append(psutil.Process(p.pid))
            except psutil.NoSuchProcess:
                pass  # already exited; the wait loop below reports it
        # Its own logger: the worker modules already configure the root logger (system.log).
        resource_log = logging.getLogger(f"resource.{cam_id}")
        handler = logging.FileHandler(f"{cam_id}_resource_log.txt")
        handler.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', '%Y-%m-%d %H:%M:%S'))
        resource_log.addHandler(handler)
        resource_log.setLevel(logging.INFO)
        resource_log.propagate = False

        def monitor_camera_pipeline(cam_id, psutil_processes):
            """Monitor CPU, RAM, and GPU usage for a single camera pipeline."""
            try:
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)  # Assuming GPU 0
                pynvml.nvmlDeviceGetUtilizationRates(handle)
            except pynvml.NVMLError:
                print(f"[MONITOR] [{cam_id}] GPU stats unavailable on this machine, monitor disabled")
                return
            while True:
                total_cpu = 0
                total_ram = 0

                # CPU and RAM sum across all processes
                for proc in psutil_processes:
                    try:
                        total_cpu += proc.cpu_percent(interval=0.1)
                        total_ram += proc.memory_info().rss / (1024 * 1024)
                    except psutil.NoSuchProcess:
                        pass  # Process ended

                # GPU figures are optional: some laptop drivers fail individual NVML queries
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    gpu = f"GPU Load: {util.gpu}%|GPU Mem Total: {meminfo.used / (1024 * 1024):.2f} MB"
                except pynvml.NVMLError:
                    gpu = "GPU: n/a"
                try:
                    pids = {proc.pid for proc in psutil_processes}
                    used = [p.usedGpuMemory for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                            if p.pid in pids and p.usedGpuMemory]
                    if used:  # Windows usually does not report per-process memory
                        gpu += f"|Pipeline GPU Mem: {sum(used) / (1024 ** 2):.2f} MB"
                except pynvml.NVMLError:
                    pass

                resource_log.info(f"[{cam_id}] CPU: {total_cpu:.2f}%|RAM: {total_ram:.2f} MB|{gpu}")

                sleep(5)  # Update every 5 seconds

        # Start monitoring thread
        def _safe_monitor(*args):
            # NVML can fail intermittently (e.g. on laptops); never let monitoring kill a run.
            try:
                monitor_camera_pipeline(*args)
            except Exception as e:
                print(f"[MONITOR] [{cam_id}] stopped: {e}")

        monitor_thread = Thread(target=_safe_monitor, args=(cam_id, psutil_processes))
        monitor_thread.daemon = True
        monitor_thread.start()

        # Coordinated shutdown: wait until the source ends, the user quits ('q') or a worker
        # dies, let the queues drain, then stop every stage and join the processes.
        def failed_worker():
            for name, p in zip(names, child_processes):
                code = p.exitcode  # read before display_stop: 'q' sets the flag, then exits
                if code is None:
                    continue
                if code == 0 and (p is capture_process or (p is display_process and display_stop.value)):
                    continue
                return f"{name} worker exited unexpectedly (exit code {code})"
            return None

        names = ["capture", "yolo", "tracker"] + (["face"] if use_face else []) + ["display"]
        while True:
            failure = failed_worker()
            if failure or display_stop.value or not capture_process.is_alive():
                break
            sleep(0.5)
        if not failure and not display_stop.value:
            sleep(3)  # let in-flight frames reach the display
            failure = failed_worker()
    finally:
        _shutdown(cam_id, child_processes, all_stop_flags)

    if failure:
        print(f"[MAIN] [{cam_id}] FAILED: {failure}")
        raise SystemExit(1)
    print(f"[MAIN] [{cam_id}] Shutdown complete")
