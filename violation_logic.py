"""Geometry helpers and the violation decision logic."""
import csv
import os
import time

import cv2
import numpy as np

import config
from tracking import TrackState


def point_in_polygon(point, polygon):
    contour = np.array(polygon, dtype="int32")
    pt = (float(point[0]), float(point[1]))
    return cv2.pointPolygonTest(contour, pt, False) >= 0


def side_of_line(point, line):
    """Sign of the cross product tells which side of the line a point is on."""
    (x1, y1), (x2, y2) = line
    x, y = point
    return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)


class ViolationManager:
    def __init__(self, zone_polygon, stop_line):
        self.zone_polygon = zone_polygon
        self.stop_line = stop_line
        self.tracks = {}
        self._start_side = {}  # which side of the stop line each track entered on
        self.counts = {"entered_zone": 0, "evaluated": 0,
                        "violation": 0, "compliant": 0, "abandoned": 0}
        os.makedirs(config.VIOLATIONS_DIR, exist_ok=True)
        self._init_log()

    def _init_log(self):
        if not os.path.exists(config.LOG_CSV):
            with open(config.LOG_CSV, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["timestamp", "track_id", "verdict", "snapshot_path"])

    def get_or_create(self, track_id):
        if track_id not in self.tracks:
            self.tracks[track_id] = TrackState(track_id)
        return self.tracks[track_id]

    def update(self, track_id, centroid, frame_idx, frame_for_snapshot):
        """Call once per frame for every currently-detected vehicle track.
        Returns 'violation', 'compliant', or None (no new verdict this frame)."""
        state = self.get_or_create(track_id)
        state.update(centroid, frame_idx)

        if state.evaluated:
            return None

        inside = point_in_polygon(centroid, self.zone_polygon)
        if inside:
            if not state.in_zone:
                state.in_zone = True
                self.counts["entered_zone"] += 1
                self._start_side[track_id] = side_of_line(centroid, self.stop_line)
            state.register_zone_frame()

        # Once a track has entered the zone at least once, keep checking for
        # a line-crossing on every subsequent frame -- NOT only while the
        # centroid happens to still be inside the polygon right now. The
        # crossing frame itself is very often just outside the polygon
        # (especially if you drew the zone flush with the line, or there's
        # any gap between processed frames), so requiring "currently inside"
        # here was silently dropping most real crossings before a verdict
        # was ever reached.
        if not state.in_zone:
            return None

        current_side = side_of_line(centroid, self.stop_line)
        start_side = self._start_side.get(track_id, current_side)
        crossed = (current_side == 0) or (
            (current_side > 0) != (start_side > 0) and start_side != 0)

        if not crossed:
            return None

        state.evaluated = True
        verdict = "compliant" if state.has_stopped else "violation"
        self.counts["evaluated"] += 1
        self.counts[verdict] += 1
        self._log(track_id, verdict, frame_for_snapshot)
        return verdict

    def _log(self, track_id, verdict, frame):
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        snapshot_path = ""
        if verdict == "violation":
            snapshot_path = os.path.join(
                config.VIOLATIONS_DIR, f"{timestamp}_track{track_id}.jpg")
            cv2.imwrite(snapshot_path, frame)
        with open(config.LOG_CSV, "a", newline="") as f:
            csv.writer(f).writerow([timestamp, track_id, verdict, snapshot_path])

    def prune_stale(self, frame_idx):
        stale = [tid for tid, st in self.tracks.items()
                 if frame_idx - st.last_seen_frame > config.MAX_TRACK_AGE_FRAMES]
        for tid in stale:
            st = self.tracks[tid]
            if st.in_zone and not st.evaluated:
                # entered the monitored zone but its track was lost (left
                # frame, occlusion, blur, ID switch...) before ever crossing
                # the line -- logged separately so you can tell "no verdict
                # reached" apart from a genuine compliant/violation outcome
                self.counts["abandoned"] += 1
                self._log(tid, "abandoned_no_verdict", None)
            del self.tracks[tid]
            self._start_side.pop(tid, None)
