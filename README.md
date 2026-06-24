# Stop Sign Violation Detector (Live Camera)

Detects vehicles that fail to stop at a stop sign, using YOLOv8 for
detection, ByteTrack (built into Ultralytics) for tracking, and a one-time
manual calibration of the stop line / approach zone for your camera angle.

## How it works

1. **Detect & track**: YOLOv8 finds vehicles (car/motorcycle/bus/truck) and
   stop signs each frame; Ultralytics' built-in tracker assigns a persistent
   ID to each vehicle across frames.
2. **Calibrate once**: on first run, click 2 points to draw the **stop
   line**, then 3+ points to outline the **approach zone** (the area before
   the line where "did it stop" gets checked). This is saved to
   `zone_config.json` and reused automatically on later runs.
3. **Estimate speed**: each track's recent centroid positions are used to
   estimate a smoothed pixel speed. If that speed stays below a threshold
   for several consecutive frames *while inside the approach zone*, the
   vehicle is marked "stopped."
4. **Verdict on line-crossing**: the moment a tracked vehicle's centroid
   crosses the stop line, it's logged as `compliant` (it stopped first) or
   `violation` (it didn't). Violations save a snapshot image.

## Setup

```bash
pip install -r requirements.txt
```

First run downloads `yolov8n.pt` automatically (needs internet once).

## Run

```bash
python main.py
```

- A calibration window opens on first run — click the stop line endpoints,
  press ENTER, click the zone polygon points, press ENTER.
- Press **q** to quit, **r** to redraw the calibration at any time.
- Pass `--recalibrate` to force redoing calibration on startup even if
  `zone_config.json` already exists.

## Output

- Live window with bounding boxes, track IDs, live speed, and a red
  "VIOLATION DETECTED" banner when one occurs.
- A diagnostic line at the bottom: `entered zone N | evaluated N | violations
  N | compliant N | abandoned (no verdict) N`. Use this to tell apart "the
  model correctly judged this car compliant" from "this car's track was
  lost before a verdict was ever reached" — if `abandoned` is high relative
  to `entered zone`, your bottleneck is tracking/detection continuity, not
  the stop-speed threshold.
- `violations/violations_log.csv` — one row per evaluated or abandoned
  vehicle (timestamp, track ID, verdict, snapshot path). `verdict` is one
  of `compliant`, `violation`, or `abandoned_no_verdict`.
- `violations/<timestamp>_track<id>.jpg` — snapshot saved only for actual
  violations.

## Tuning (in `config.py`)

If you're trying to increase how many real violations get *caught*, check
the diagnostic counters above first. `STOP_SPEED_THRESHOLD_PX_S` only
affects the verdict for tracks that already reach evaluation — if most
tracks are landing in `abandoned`, none of these will help until tracking
continuity improves (see capture/blur/tracker advice below).

| Setting | Effect |
|---|---|
| `STOP_SPEED_THRESHOLD_PX_S` | Pixel speed below which a vehicle counts as "stopped." Lower this for cameras far from the intersection (vehicles move fewer px/sec); raise it for close-up shots. Only matters once a track is evaluated. |
| `STOP_FRAMES_REQUIRED` | How many consecutive slow frames are needed to confirm a stop. Too low = brief slowdowns get wrongly marked "stopped" (fewer violations than reality); too high = needs more in-zone time than a fast approach gives it, which can also suppress real violations because `has_stopped` simply never gets the chance to flip. |
| `SPEED_SMOOTHING_WINDOW` | Frames averaged into the speed estimate. Larger = smoother but slower to react; with a small approach zone and a fast car, a too-large window can mean the speed estimate never catches up before the crossing. |
| `MAX_TRACK_AGE_FRAMES` | How long a lost track is kept before being abandoned. Raise this if cars are frequently landing in `abandoned` due to brief detection gaps (not enough time to reappear and get re-matched). |
| `CONFIDENCE_THRESHOLD` | YOLO detection confidence cutoff. Lower it somewhat (e.g. 0.3) if cars are dropping out of detection (and therefore out of tracking) right as they approach the line. |
| `track_high_thresh` / `new_track_thresh` in `bytetrack_fast.yaml` | Lower these if vehicles aren't being tracked consistently enough to survive from zone-entry to line-crossing. |
| `MODEL_PATH` | Swap to `yolov8s.pt`/`yolov8m.pt` for better accuracy at the cost of speed, if your machine has a GPU. |

**Calibration tip:** when you re-run calibration, draw the approach-zone
polygon so it extends a bit *past* the stop line (into the intersection),
not flush with it. This gives the crossing-detection logic more frames of
margin to register the crossing even when there's a gap between processed
frames.

## Troubleshooting: missed detections / lost tracking on fast-moving cars

There are three separate causes, and the fix is different for each. Run
`python main.py` and watch the `process __ fps | camera __ fps` readout in
the bottom-left of the window to tell which one applies to you:

**1. Real motion blur baked into the frame** (the car itself looks smeared
even in a single still frame). This is your camera's auto-exposure picking
a slow shutter speed, usually because the scene is dim. No detection model
can recover detail the sensor already smeared away. Fix:
- Set `MANUAL_EXPOSURE = True` in `config.py` and lower `EXPOSURE_VALUE`
  (more negative) until blur drops. The image will get darker — add more
  scene lighting to compensate. Support for these exact values is
  backend/OS/camera-dependent; treat the starting value as a guess and
  tune from there.
- If you can't add enough light, consider a camera with a **global
  shutter**; cheap consumer webcams use a rolling shutter that smears fast
  motion much more than industrial/security cameras built for this.

**2. `camera fps` is much higher than `process fps`** — your detector can't
keep up with the camera, so each analyzed frame is far apart in time and
the car has moved a large distance between them, which both looks jumpy on
screen and breaks the tracker's frame-to-frame matching. Fix:
- Lower `INFERENCE_IMGSZ` in `config.py` (try 384 or 320) to trade some
  accuracy for speed.
- Run on a machine with a GPU if you have one — `yolov8n.pt` on CPU is
  usually the bottleneck.
- The threaded capture in `capture.py` already prevents frame backlog from
  making this worse than it has to be.

**3. Track ID keeps changing for the same car** (you see the bounding box
flicker between different ID numbers as the car crosses) — a few
consecutively missed/blurred detections cause ByteTrack to drop the old ID
and assign a new one, which resets that vehicle's "has it stopped yet"
progress and can cause both missed violations and false ones for
fast-moving cars. `bytetrack_fast.yaml` already raises `track_buffer` (keep
a lost track alive longer) and `match_thresh` (tolerate bigger jumps
between frames) versus Ultralytics' defaults — if you're still seeing ID
switches, try raising `track_buffer` further (e.g. to 150) in that file.

In practice, #1 and #2 are usually the root cause and #3 is a symptom of
them — fixing exposure and throughput first will usually fix tracking too.

## Known limitations

- Speed is measured in **pixels/second**, not real-world units — it isn't
  calibrated to actual mph/kph, so the threshold is relative to your
  specific camera distance and angle. Watch the on-screen `px/s` readout
  for a few real vehicles passing through to pick a good threshold.
- Heavy occlusion (vehicles blocking each other) can cause a track ID to
  switch mid-approach, which may reset its "stopped" progress.
- Only the first stop line/zone you calibrate is monitored; for an
  intersection with multiple approaches, run a separate instance per
  camera/approach.
- Built for one stop sign / approach per camera. If multiple stop signs are
  visible, all vehicles are still only checked against the single
  calibrated zone.
