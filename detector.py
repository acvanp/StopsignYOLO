"""Thin wrapper around the Ultralytics YOLO model for detection + tracking."""
from ultralytics import YOLO

import config


class Detector:
    def __init__(self):
        self.model = YOLO(config.MODEL_PATH)

    def track(self, frame):
        """Runs detection + ByteTrack tracking on a single frame.
        Returns the Ultralytics Results object for that frame."""
        results = self.model.track(
            frame,
            persist=True,
            conf=config.CONFIDENCE_THRESHOLD,
            imgsz=config.INFERENCE_IMGSZ,
            tracker=config.TRACKER_CONFIG,
            classes=list(config.VEHICLE_CLASS_IDS | {config.STOP_SIGN_CLASS_ID}),
            verbose=False,
        )
        return results[0]
