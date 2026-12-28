import cv2
from datetime import datetime, timedelta
from time import perf_counter, sleep
import _queue
from threading import Thread, Lock
import numpy as np
from pathlib import Path
from frame_skip_fun import safe_put_to_queue
from display_helper_functions import display_mem_updater
from frame_skip_fun import safe_put_to_queue

display_mem = dict()
display_mem_lock = Lock()
known_ids = []
last_reset = datetime.now()
reset_interval = timedelta(seconds=36000)
flags = [0, 0, 0] # tracker_id, known_ids_update, prev_id

def display_worker(tracker_to_display_q, display_to_face_rec_queue,
                   face_rec_to_display_q,
                   display_stop, track_reset,
                   cam_id,
                   output_fps=24, save_path=None, headless=False, use_face=True,
                   show_tracks=False):


    print("[DISPLAY] Loop started")
    frame_interval = 1 / output_fps
    fps_counter = 0
    frame_count = 0
    fps_display = 0
    fps_timer = datetime.now()
    prev_bbox = np.empty((0, 8))
    global display_mem
    global known_ids
    global display_mem_lock
    clear_prev = 0
    writer = None
    frame_log = None
    track_log = None  # per-frame drawn boxes (frame,track_id,name,state,x1,y1,x2,y2,fresh)
    if save_path:
        track_log = open(Path(save_path).with_suffix('.tracks.csv'), 'w')
        track_log.write('frame,track_id,name,state,x1,y1,x2,y2,fresh\n')
    frames_written = 0
    latency_ms = 0.0
    fps_history = []  # one entry per second, first (partial) second skipped
    stats_start = None
    known_ids_array = np.array(known_ids, dtype=np.int32)

    Thread(target=display_mem_updater, kwargs={'face_rec_to_display_q':face_rec_to_display_q,
                                               'track_reset':track_reset,
                                               'display_mem': display_mem, 'display_mem_lock': display_mem_lock,
                                               'reset_interval': reset_interval, 'known_ids': known_ids,
                                               'flags': flags
                                               },
           daemon=True).start()

    while True:
        if display_stop.value:
            break

        curr_time = datetime.now()
        loop_start = perf_counter()

        try:
            frame_get = perf_counter()
            people_tracks, yolo_detections, frame_array, timestamp, cam_id, curr_id, fresh = tracker_to_display_q.get(timeout=0.5)  # Wait up to 1 second for a frame

            clean_frame = frame_array.copy()  # Face embeddings must not see drawn overlays.
            # Frame skipping (original design): YOLO + tracker only run on "fresh" frames.
            # On the skipped frames in between, re-draw the last tracker output.
            if fresh:
                draw_bbox = people_tracks
                prev_bbox = people_tracks.copy()
            else:
                draw_bbox = prev_bbox

            if flags[0] != curr_id:
                print(f"DISPLAY TRACKER ID CHANGED curr {curr_id} old {flags[0]}")
                with display_mem_lock:
                    print("DISPLAY -- MEMORY LOCKED")
                    print(f"DISPLAY display mem {display_mem}")
                    print(f"DISPLAY known_ids {known_ids}")
                    print(f"DISPLAY known_ids array {known_ids_array}")

                    display_mem.clear()
                    known_ids.clear()
                    known_ids_array = np.array(known_ids, dtype=np.int32)
                    flags[2] = flags[0]
                    flags[0] = curr_id

                    print(f"DISPLAY display mem {display_mem}")
                    print(f"DISPLAY known_ids {known_ids}")
                    print(f"DISPLAY known_ids array {known_ids_array}")
                    print(f"DISPLAY TRACKER ID CHANGED curr {curr_id} old {flags[0]} f2 {flags[2]}")


            with display_mem_lock:

                if flags[1] == 1:
                    known_ids_array = np.array(known_ids, dtype=np.int32)
                    flags[1] = 0

                if show_tracks:
                    # Everyone the tracker follows gets a thin grey box; named people are drawn below.
                    for tbbox in draw_bbox[~np.isin(draw_bbox[:, 4], known_ids_array)]:
                        x1, y1, x2, y2, tid = (int(v) for v in tbbox[:5])
                        cv2.rectangle(frame_array, (x1, y1), (x2, y2), (170, 170, 170), 1)
                        cv2.putText(frame_array, f"T{tid}", (x1 + 3, y1 + 16),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
                        if track_log is not None:
                            track_log.write(f"{frames_written},{tid},,,{x1},{y1},{x2},{y2},{int(fresh)}\n")

                if not len(known_ids) == 0:
                    # A name on two boxes in the same frame is marked uncertain.
                    shown = [display_mem[t]['name'] for t in draw_bbox[:, 4] if t in display_mem]
                    for tbbox in draw_bbox[np.isin(
                            draw_bbox[:, 4], known_ids_array)]:
                        x1, y1, x2, y2, tid, _, _, _ = tbbox
                        name = display_mem[tid]['name']
                        conf = display_mem[tid]['conf']
                        display_mem[tid]['last_seen'] = curr_time
                        # Green = a face match confirmed this name within the last second.
                        # Amber = no recent face (turned away / occluded): the name is carried
                        # purely by the track_id -> name map while the tracker keeps the ID.
                        fresh_face = perf_counter() - display_mem[tid].get('face_seen', 0) < 1.0
                        colour = (0, 255, 0) if fresh_face else (255, 176, 0)
                        state = f"{conf:.2f}" if fresh_face else "memory"
                        uncertain = shown.count(name) > 1
                        if uncertain:
                            colour, state = (255, 80, 80), "uncertain"  # frame is RGB: red
                        if track_log is not None:
                            track_log.write(f"{frames_written},{int(tid)},{name},{state},"
                                            f"{int(x1)},{int(y1)},{int(x2)},{int(y2)},{int(fresh)}\n")

                        # Draw bounding box
                        cv2.rectangle(frame_array, (int(x1), int(y1)), (int(x2), int(y2)), colour, 2)

                        label = f"{name}{'?' if uncertain else ''} | T{int(tid)} | {state}"
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        ly = max(th + 8, int(y1))
                        cv2.rectangle(frame_array, (int(x1), ly - th - 8), (int(x1) + tw + 8, ly), colour, -1)
                        cv2.putText(frame_array, label, (int(x1) + 4, ly - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, lineType=cv2.LINE_AA)


            # Unknown tracks remain internal. Only face-associated identities are drawn.

            # No sleep-pacing here: capture already paces frames to output_fps. Pacing the
            # consumer at the same rate as the producer meant any jitter left a permanent
            # backlog (queue full -> ~10 frames / ~450 ms of latency that never drained).

            fps_counter += 1
            if (curr_time - fps_timer).total_seconds() >= 1.0:
                fps_display = fps_counter
                fps_counter = 0
                fps_timer = curr_time
                if stats_start is not None:
                    fps_history.append(fps_display)
                    print(f"[STATS] {cam_id} fps={fps_display} latency_ms={latency_ms:.0f}", flush=True)
                stats_start = stats_start or curr_time

            # HUD: camera, live display FPS, capture->display latency (dark panel, top-left)
            hud = frame_array[0:58, 0:300]
            hud[:] = (hud * 0.35).astype(np.uint8)
            cv2.putText(frame_array, f"{cam_id}"[:24], (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame_array, f"FPS {fps_display}  |  latency {latency_ms:.0f} ms", (8, 47),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)

            display_time = datetime.now()
            latency_ms = (display_time - datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S.%f")).total_seconds() * 1000

            bgr = cv2.cvtColor(frame_array, cv2.COLOR_RGB2BGR)
            if save_path:
                if writer is None:
                    h, w = bgr.shape[:2]
                    writer = cv2.VideoWriter(str(save_path), cv2.VideoWriter_fourcc(*'mp4v'),
                                             output_fps, (w, h))
                    frame_log = open(Path(save_path).with_suffix('.frames.csv'), 'w')
                    frame_log.write('frame,display_wall_s,fps,latency_ms,fresh\n')
                writer.write(bgr)
                # Wall-clock time of every shown frame: lets make_demo_video.py replay the run
                # at true real-time speed instead of assuming a constant output_fps.
                frame_log.write(f"{frames_written},{perf_counter():.4f},{fps_display},{latency_ms:.0f},{int(fresh)}\n")
                frames_written += 1
            if not headless:
                cv2.imshow(str(cam_id), bgr)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    display_stop.value = True  # Or set your global stop flag
                    break

            if use_face and people_tracks.size > 0 and frame_count > 1:
                frame_count = 0
                safe_put_to_queue(display_to_face_rec_queue, (clean_frame, people_tracks, timestamp, curr_id))

            frame_count += 1

        except _queue.Empty:
            if display_stop.value:
                print("[DISPLAY] Stop Received")
                break
            sleep(0.01)
            continue
    if writer is not None:
        writer.release()
        frame_log.close()
    if track_log is not None:
        track_log.close()
    if fps_history:
        steady = fps_history[1:-1] or fps_history
        print(f"[STATS] {cam_id} SUMMARY mean_fps={sum(steady)/len(steady):.1f} "
              f"min={min(steady)} max={max(steady)} seconds={len(steady)}", flush=True)
    # cv2.destroyAllWindows()
    print("[DISPLAY] STOPPED")