"""Low-latency camera capture.

A background thread continuously reads frames from the camera and keeps
only the newest one. Without this, OpenCV's default capture queues frames
internally — if your processing (detection + tracking) is even slightly
slower than the camera's frame rate, you fall further and further behind
and end up displaying/analyzing stale frames. Combined with a fast-moving
car, that backlog is a big part of why motion looks jumpy/blurry and why
tracks get lost: each *processed* frame represents a much bigger jump in
the vehicle's position than it should.
"""
import threading
import time

import cv2

import config


class ThreadedCamera:
    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera source {source!r}.")

        # Ask for a minimal internal buffer where the backend supports it,
        # so frames don't pile up if our processing falls behind.
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, config.BUFFER_SIZE)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.CAPTURE_FPS)

        if config.MANUAL_EXPOSURE:
            # Disable auto-exposure and force a short, fixed exposure time.
            # A slow auto-selected shutter speed (common indoors / in low
            # light) is the single biggest cause of real motion blur baked
            # into each frame -- no amount of better detection code can
            # recover detail that the camera itself smeared away.
            #
            # NOTE: support for these two properties is highly backend/OS/
            # camera dependent. On Linux V4L2 webcams, 0.25 below typically
            # means "manual mode"; on some Windows/DirectShow backends try
            # 1 instead, and the EXPOSURE scale also varies (some cameras
            # take a single negative exponent like -6, others take raw
            # microseconds). Check by printing achieved brightness and
            # adjusting EXPOSURE_VALUE in config.py until blur reduces
            # without the image getting too dark. If you need it dark-room
            # bright AND sharp, you likely need more scene lighting -- a
            # shorter exposure always means less light hits the sensor.
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, config.EXPOSURE_VALUE)

        self.lock = threading.Lock()
        self.latest_frame = None
        self.frame_ready = False
        self.running = True
        self.capture_fps = 0.0
        self.last_frame_time = time.time()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        time.sleep(0.3)  # give the first frame a moment to arrive

    def _update(self):
        last_t = time.time()
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                continue
            now = time.time()
            dt = now - last_t
            last_t = now
            if dt > 0:
                # light smoothing so the readout doesn't jitter wildly
                inst_fps = 1.0 / dt
                self.capture_fps = (0.9 * self.capture_fps + 0.1 * inst_fps
                                     if self.capture_fps else inst_fps)
            with self.lock:
                self.latest_frame = frame
                self.frame_ready = True
                self.last_frame_time = now

    def read(self):
        with self.lock:
            if not self.frame_ready:
                return False, None
            return True, self.latest_frame.copy()

    @property
    def seconds_since_last_frame(self):
        with self.lock:
            return time.time() - self.last_frame_time

    def release(self):
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()
