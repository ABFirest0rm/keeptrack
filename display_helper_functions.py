from time import sleep, perf_counter
from queue import Full, Empty
from datetime import datetime, timedelta
import logging
import _queue

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("system.log"),
        logging.StreamHandler()  # optional: keep for minimal console
    ]
)

log = logging.getLogger("realtime")

def stop_all(all_stop_flags):
    for flag in all_stop_flags:
        flag.value = False



CONFIRM_NEW = 2      # agreeing matches before a track is first named
CONFIRM_REPLACE = 3  # consecutive contradicting matches before a name is replaced


def confirm_face_matches(display_mem, candidates, tid_name_map, now):
    """Fold one face-rec result ({track_id: {name, conf, last_seen}}) into the track->name map.

    A name needs repeated agreement before it is shown or replaced. Several tracks may still
    hold the same name. candidates is {track_id: [name, count, best_conf]}.
    'face_seen' = time of the last agreeing face match (green label vs amber 'memory').
    Returns True if a track was named or renamed.
    """
    changed = False
    for tid, match in tid_name_map.items():
        current = display_mem.get(tid)
        if current is not None and current['name'] == match['name']:
            candidates.pop(tid, None)  # agreement resets any contradiction streak
            current['face_seen'] = now
            current['conf'] = max(current['conf'], match['conf'])
            continue
        name, count, conf = candidates.get(tid, (None, 0, 0.0))
        if name != match['name']:
            count, conf = 0, 0.0
        count, conf = count + 1, max(conf, match['conf'])
        if count < (CONFIRM_NEW if current is None else CONFIRM_REPLACE):
            candidates[tid] = [match['name'], count, conf]
            continue
        candidates.pop(tid, None)
        display_mem[tid] = {'name': match['name'], 'conf': conf,
                            'last_seen': match['last_seen'], 'face_seen': now}
        changed = True
    return changed


def display_mem_updater(face_rec_to_display_q, track_reset,
                        display_mem, display_mem_lock,
                        reset_interval, known_ids, flags):
    candidates = {}

    last_reset = datetime.now()
    timeout = timedelta(seconds=3)
    update = False
    while True:
        curr_time = datetime.now()
        if (curr_time - last_reset) > reset_interval:
            print(f"More than {reset_interval} seconds since last reset")

            print(f"DISPLAY MEM LOCKED HELPER")
            ids_to_del = []
            for tid in known_ids:
                last_seen = display_mem[tid]['last_seen']
                elapsed = curr_time - last_seen

                if elapsed > timeout:
                    update = True
                    ids_to_del.append(tid)
            print(f"HELPER Ids to del {ids_to_del}")
            if update:
                print(f"HELPER DELETING IDS")
                with display_mem_lock:
                    print(f"HELPER display mem{display_mem}")
                    print(f"HELPER kid{known_ids}")
                    for tid in ids_to_del:  # was `known_ids`: one expiry wiped every name
                        display_mem.pop(tid, None)
                    known_ids.clear()
                    known_ids.extend(display_mem.keys())

                    print(f"HELPER display mem after{display_mem}")
                    print(f"HELPER kid after{known_ids}")
                    flags[1] = 1
                    update = False

            if len(known_ids) == 0:
                track_reset.value = True
            last_reset = curr_time

        if not face_rec_to_display_q.empty():
            try:
                frame_get = perf_counter()
                tid_name_map, curr_id = face_rec_to_display_q.get(timeout=0.5)
                if curr_id != flags[0] and curr_id == flags[2]:
                    continue

                if len(tid_name_map) != 0:
                    with display_mem_lock:
                        if confirm_face_matches(display_mem, candidates, tid_name_map, perf_counter()):
                            known_ids.clear()
                            known_ids.extend(display_mem.keys())
                            flags[1] = 1
                else:
                    pass

            except _queue.Empty:
                pass
                print("[DISPLAY] Face Frame queue is unexpectedly empty.")

        else:
            sleep(0.05)  # was 1 s: names appeared up to a second after the face match
