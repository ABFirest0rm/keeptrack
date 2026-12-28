import time
import av
from time import  perf_counter
from datetime import datetime
from frame_skip_fun import safe_put_to_queue


def capture_video(source, cap_to_yolo_q,
                  capture_stop, cam_id,
                  source_type, output_fps=24,
                  width=None, height=None,
                  ready=None, n_ready=0, ready_timeout=240):
    print("[CAPTURE] Main started")

    # Don't start reading until the models in the other stages are loaded,
    # otherwise the first seconds of a file are dropped while they warm up.
    if ready is not None:
        deadline = time.monotonic() + ready_timeout
        while ready.value < n_ready and not capture_stop.value:
            if time.monotonic() > deadline:
                raise TimeoutError(f"[CAPTURE] only {ready.value}/{n_ready} model workers "
                                   f"ready after {ready_timeout}s")
            time.sleep(0.1)

    # Open video container and stream
    if source_type == "camera":
        container = av.open(source, format='dshow')
    else:
        container = av.open(source)

    stream = container.streams.video[0]
    stream.thread_type = 'AUTO'

    # Determine frame resolution
    if width is None:
        width = stream.width
    if height is None:
        height = stream.height

    print("[CAPTURE] Loop started")
    # Files are replayed like a live camera: wall-clock 1x speed, decimated to output_fps
    # (a 30 fps file at output_fps=24 drops 1 frame in 5 instead of playing at 0.8x).
    # Cameras already arrive in real time, so they are only decimated, never slept.
    src_fps = float(stream.average_rate or output_fps)
    keep_every = max(1.0, src_fps / output_fps)
    play_fps = min(src_fps, output_fps)  # a source slower than the target keeps its own speed
    next_keep = 0.0
    decoded = 0
    kept = 0
    t0 = None
    try:
        for packet in container.demux(stream):
            for frame in packet.decode():
                if capture_stop.value:
                    return

                decoded += 1
                if decoded - 1 < next_keep:
                    continue
                next_keep += keep_every

                if source_type != "camera":
                    if t0 is None:
                        t0 = time.perf_counter()
                    sleep_time = t0 + kept / play_fps - time.perf_counter()
                    if sleep_time > 0:
                        time.sleep(sleep_time)
                    elif sleep_time < -2 / play_fps:
                        # Fell behind (e.g. a stall): skip this frame like a live camera
                        # would, rather than bursting frames out to catch up.
                        kept += 1
                        continue
                kept += 1

                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]  # up to milliseconds
                if frame.width != width or frame.height != height:
                    frame = frame.reformat(width=width, height=height, format='rgb24')
                frame_array = frame.to_ndarray(format='rgb24')

                safe_put_to_queue(cap_to_yolo_q, (frame_array, timestamp, cam_id))

    except Exception as e:
        print(f"[capture_loop] AVError: {e}")
        raise  # a non-zero exit code tells the parent this was not a normal end of video
    finally:
        container.close()

    print("[CAPTURE] STOPPED..")