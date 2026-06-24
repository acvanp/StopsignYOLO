"""Per-track state: recent positions/timestamps and a smoothed speed estimate."""
import time
from collections import deque

import config


class TrackState:
    """Tracks recent centroid positions for a single vehicle track and
    derives a smoothed speed in pixels/second, plus whether it has come
    to a stop while inside the monitored approach zone."""

    def __init__(self, track_id):
        self.track_id = track_id
        self.positions = deque(maxlen=config.SPEED_SMOOTHING_WINDOW + 1)
        self.timestamps = deque(maxlen=config.SPEED_SMOOTHING_WINDOW + 1)
        self.in_zone = False
        self.has_stopped = False
        self.consecutive_slow_frames = 0
        self.evaluated = False  # True once a final verdict has been logged
        self.last_seen_frame = 0

    def update(self, centroid, frame_idx):
        self.positions.append(centroid)
        self.timestamps.append(time.time())
        self.last_seen_frame = frame_idx

    @property
    def speed_px_s(self):
        if len(self.positions) < 2:
            return 0.0
        (x0, y0), (x1, y1) = self.positions[0], self.positions[-1]
        dt = self.timestamps[-1] - self.timestamps[0]
        if dt <= 0:
            return 0.0
        dist = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        return dist / dt

    def register_zone_frame(self):
        """Call once per frame while this track is inside the approach zone."""
        if self.speed_px_s < config.STOP_SPEED_THRESHOLD_PX_S:
            self.consecutive_slow_frames += 1
            if self.consecutive_slow_frames >= config.STOP_FRAMES_REQUIRED:
                self.has_stopped = True
        else:
            self.consecutive_slow_frames = 0
