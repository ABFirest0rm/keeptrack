import torch
from yolo_fn import detect_yolo
from time import perf_counter, sleep
from get_models_transforms import get_yolo
from frame_skip_fun import safe_put_to_queue
import numpy as np
import _queue

def yolo_worker(cap_to_yolo_q, yolo_to_tracker_q,
                yolo_stop, width=1280, height=720, ready=None, detect_every=2):
    # detect_every=2 is the original cadence: detect + track on every 2nd frame, the display
    # holds the last boxes on the frames in between. 1 = detect on every frame (heavier).
    print(f"[YOLO] Yolo started (detect every {detect_every} frame(s))")
    detect_every = max(1, int(detect_every))
    frame_index = 0
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    yolo, yolo_transform = get_yolo(device=device)
    if ready is not None:
        with ready.get_lock():
            ready.value += 1
    with torch.inference_mode():
        while True:
            if yolo_stop.value:
                break

            try:
                frame_get = perf_counter()
                frame_array, timestamp, cam_id = cap_to_yolo_q.get(timeout=0.5)  # Wait up to 1 second for a frame

            except _queue.Empty:
                if yolo_stop.value:
                    break
                sleep(0.01)
                continue

            alt_frame = frame_index % detect_every == 0
            frame_index += 1
            # Box scale comes from the actual frame, so native-resolution sources work too.
            x_ratio = frame_array.shape[1] / 640
            y_ratio = frame_array.shape[0] / 640
            if alt_frame:
                yolo_detections = detect_yolo(model=yolo,
                                              transform=yolo_transform,
                                              x_ratio=x_ratio, y_ratio=y_ratio,  # # original / resized
                                              frame_rgb=frame_array, conf_thresh=0.5, device=device)

            else:
                yolo_detections = np.empty((0, 6))

            safe_put_to_queue(yolo_to_tracker_q, (yolo_detections,
                                                  frame_array,
                                                  timestamp,
                                                  cam_id,
                                                  alt_frame))

    print("[YOLO] STOPPED")