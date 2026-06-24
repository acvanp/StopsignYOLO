"""One-time interactive calibration: click points on a live frame to define

  1) the STOP LINE vehicles must come to a stop before crossing
  2) the APPROACH ZONE polygon in which "did it stop" is evaluated

Results are saved to zone_config.json and reloaded automatically on later
runs, so you only need to do this once per camera position.
"""
import json
import os

import cv2
import numpy as np

ZONE_FILE = "zone_config.json"


def _pts(polygon):
    return np.array(polygon, dtype="int32")


def _collect_points(window_name, base_frame, instructions, min_points, finish_key):
    """Shared click-collection loop. Press `finish_key` once enough points
    are placed, or ESC to abort early."""
    points = []
    display = base_frame.copy()

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            cv2.circle(display, (x, y), 5, (255, 0, 0), -1)
            if len(points) > 1:
                cv2.line(display, points[-2], points[-1], (255, 0, 0), 2)

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_click)

    while True:
        show = display.copy()
        cv2.putText(show, instructions, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(show, f"{len(points)} point(s) placed", (10, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow(window_name, show)
        key = cv2.waitKey(20) & 0xFF
        if key == finish_key and len(points) >= min_points:
            break
        if key == 27:  # ESC
            break
    return points, display


def calibrate(frame):
    print("\n--- Calibration ---")
    print("Step 1: click the 2 endpoints of the STOP LINE, then press ENTER.")
    stop_line, display = _collect_points(
        "Calibration",
        frame,
        "Click 2 points for the STOP LINE, then press ENTER",
        min_points=2,
        finish_key=13,
    )
    stop_line = stop_line[:2]

    print("Step 2: click 3+ points outlining the APPROACH ZONE polygon "
          "(the area before the line where stopping is checked), "
          "then press ENTER.")
    zone_points, _ = _collect_points(
        "Calibration",
        display,
        "Click 3+ points for the APPROACH ZONE, then press ENTER",
        min_points=3,
        finish_key=13,
    )

    cv2.destroyWindow("Calibration")

    config = {"stop_line": stop_line, "zone_polygon": zone_points}
    with open(ZONE_FILE, "w") as f:
        json.dump(config, f)
    print(f"Saved calibration to {ZONE_FILE}\n")
    return config


def load_or_calibrate(frame, force=False):
    if not force and os.path.exists(ZONE_FILE):
        with open(ZONE_FILE) as f:
            data = json.load(f)
        data["stop_line"] = [tuple(p) for p in data["stop_line"]]
        data["zone_polygon"] = [tuple(p) for p in data["zone_polygon"]]
        print(f"Loaded existing calibration from {ZONE_FILE} "
              f"(run with --recalibrate, or press 'r' while running, to redo it).")
        return data
    return calibrate(frame)
