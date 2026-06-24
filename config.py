"""Configuration for the stop-sign violation detector."""

# --- Camera / capture ---
CAMERA_SOURCE = 1  # 0 = default webcam. Use an RTSP/HTTP URL string for an IP camera.
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# --- Capture performance / motion-blur mitigation ---
# Fast-moving vehicles need: (1) a short camera exposure so individual
# frames aren't smeared, and (2) processing that keeps up with the camera
# so you're not analyzing stale, backlogged frames.
CAPTURE_FPS = 30          # request a higher camera FPS from the driver
BUFFER_SIZE = 1           # keep only the newest frame; don't let old ones queue up
MANUAL_EXPOSURE = True   # set True to force a short, fixed exposure (see capture.py)
EXPOSURE_VALUE = -6       # backend/camera-specific; more negative = shorter exposure on many UVC webcams
INFERENCE_IMGSZ = 480     # lower than 640 = faster inference = smaller jump between processed frames
TRACKER_CONFIG = "bytetrack_fast.yaml"  # tolerant of brief gaps & large displacement, see that file

# --- Model ---
MODEL_PATH = "yolov8n.pt"   # nano model: fastest, best choice for live webcam on CPU
CONFIDENCE_THRESHOLD = 0.4
VEHICLE_CLASS_IDS = {2, 3, 5, 7}   # COCO ids: car, motorcycle, bus, truck
STOP_SIGN_CLASS_ID = 11            # COCO id: stop sign

# --- Speed / stop detection ---
# A track is considered "stopped" once its smoothed speed (pixels/sec) drops
# below this value for STOP_FRAMES_REQUIRED consecutive frames while inside
# the monitored zone. This is NOT a real-world speed -- a vehicle far from
# the camera covers fewer pixels/sec than one close up moving at the same
# real speed, so tune this per camera placement (lower the threshold for
# zoomed-out/far shots, raise it for close-up shots).
STOP_SPEED_THRESHOLD_PX_S = 30.0
STOP_FRAMES_REQUIRED = 3
SPEED_SMOOTHING_WINDOW = 3   # frames averaged together for the speed estimate

# How many frames a track can go undetected (occlusion, missed detection)
# before its history is dropped
MAX_TRACK_AGE_FRAMES = 30

# --- Logging ---
VIOLATIONS_DIR = "violations"
LOG_CSV = "violations/violations_log.csv"
