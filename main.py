"""Live stop-sign violation detector.

Usage:
    python main.py                  # use existing calibration if present
    python main.py --recalibrate    # force re-drawing the stop line/zone

Controls while running:
    q   - quit
    r   - re-run calibration on the current frame
"""
import argparse
import time

import cv2
import numpy as np

import config
from capture import ThreadedCamera
from detector import Detector
from violation_logic import ViolationManager
from zone_calibration import load_or_calibrate


def draw_overlay(frame, zone_polygon, stop_line):
    pts = np.array(zone_polygon, dtype="int32")
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], (0, 255, 255))
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
    cv2.polylines(frame, [pts], True, (0, 255, 255), 2)
    cv2.line(frame, stop_line[0], stop_line[1], (0, 0, 255), 3)


def box_color(state):
    if state.evaluated:
        return (0, 255, 0) if state.has_stopped else (0, 0, 255)
    return (0, 255, 0) if state.has_stopped else (0, 200, 255)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recalibrate", action="store_true")
    args = parser.parse_args()

    cam = ThreadedCamera(config.CAMERA_SOURCE)

    ok, first_frame = False, None
    for _ in range(50):  # up to ~5s for the first frame to arrive
        ok, first_frame = cam.read()
        if ok:
            break
        time.sleep(0.1)
    if not ok:
        raise RuntimeError("Could not read a frame to calibrate on.")

    zone_cfg = load_or_calibrate(first_frame, force=args.recalibrate)
    zone_polygon, stop_line = zone_cfg["zone_polygon"], zone_cfg["stop_line"]

    detector = Detector()
    manager = ViolationManager(zone_polygon, stop_line)

    frame_idx = 0
    banner_timer = 0
    proc_fps = 0.0
    last_t = time.time()

    print("Running. Press 'q' to quit, 'r' to recalibrate.")
    while True:
        ok, frame = cam.read()
        if not ok:
            continue
        if cam.seconds_since_last_frame > 2.0:
            print("Camera feed appears stalled, stopping.")
            break
        frame_idx += 1

        result = detector.track(frame)
        draw_overlay(frame, zone_polygon, stop_line)

        now = time.time()
        dt = now - last_t
        last_t = now
        if dt > 0:
            inst_fps = 1.0 / dt
            proc_fps = 0.9 * proc_fps + 0.1 * inst_fps if proc_fps else inst_fps

        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int)
            classes = boxes.cls.cpu().numpy().astype(int)

            for box, track_id, cls_id in zip(xyxy, ids, classes):
                x1, y1, x2, y2 = box.astype(int)
                track_id = int(track_id)
                cls_id = int(cls_id)

                if cls_id == config.STOP_SIGN_CLASS_ID:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                    cv2.putText(frame, "stop sign", (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
                    continue

                centroid = (int((x1 + x2) // 2), int((y1 + y2) // 2))
                verdict = manager.update(track_id, centroid, frame_idx, frame.copy())
                state = manager.get_or_create(track_id)

                if verdict == "violation":
                    banner_timer = 60

                color = box_color(state)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"ID {track_id}  {state.speed_px_s:.0f}px/s"
                if state.has_stopped:
                    label += "  STOPPED"
                cv2.putText(frame, label, (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        manager.prune_stale(frame_idx)

        if banner_timer > 0:
            cv2.putText(frame, "VIOLATION DETECTED", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            banner_timer -= 1

        cv2.putText(frame, f"process {proc_fps:4.1f} fps | camera {cam.capture_fps:4.1f} fps",
                    (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        c = manager.counts
        cv2.putText(
            frame,
            f"entered zone {c['entered_zone']} | evaluated {c['evaluated']} "
            f"| violations {c['violation']} | compliant {c['compliant']} "
            f"| abandoned (no verdict) {c['abandoned']}",
            (10, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("Stop Sign Violation Detector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            zone_cfg = load_or_calibrate(frame, force=True)
            zone_polygon, stop_line = zone_cfg["zone_polygon"], zone_cfg["stop_line"]
            manager = ViolationManager(zone_polygon, stop_line)

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
