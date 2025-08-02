import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import pandas as pd

# Constants
VIDEO_DIR = Path("datasets/testing")
CONFIDENCE_THRESHOLD = 0.2
CUMULATIVE_REP_THRESHOLD = 30
REP_COOLDOWN_FRAMES = 10
PIXEL_TO_METER = 0.00167  # Approx conversion factor
OUTPUT_CSV = Path("results/barbell_metrics.csv")

# Load model
print("📦 Loading YOLO model...")
model = YOLO("models/barbell_yolov8.pt")
print("✅ YOLO model loaded successfully")

def extract_metrics(video_path):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_idx = 0

    # Rep tracking
    reps = 0
    in_lift = False
    lift_start_y = None
    last_rep_frame = -REP_COOLDOWN_FRAMES
    current_rep_ys = []
    current_rep_ts = []
    rep_metrics = []
    timestamps = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        timestamp = frame_idx / fps

        results = model(frame, verbose=False)[0]
        detections = results.boxes
        barbell_y = None

        for box in detections:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            if model.names[cls].lower() == "barbell" and conf > CONFIDENCE_THRESHOLD:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                barbell_y = (y1 + y2) / 2
                break

        if barbell_y is not None:
            current_rep_ys.append(barbell_y)
            current_rep_ts.append(timestamp)
            timestamps.append(timestamp)

            if not in_lift:
                lift_start_y = barbell_y
                in_lift = True

            elif in_lift:
                cumulative_lift = lift_start_y - barbell_y

                if cumulative_lift > CUMULATIVE_REP_THRESHOLD and (frame_idx - last_rep_frame) > REP_COOLDOWN_FRAMES:
                    reps += 1
                    last_rep_frame = frame_idx
                    in_lift = False

                    rep_y = np.array(current_rep_ys)
                    rep_t = np.array(current_rep_ts)

                    if len(rep_t) > 1:
                        velocity = -np.gradient(rep_y, rep_t)  # px/s
                        max_idx = np.argmax(np.abs(velocity))
                        peak_velocity_px = abs(velocity[max_idx])
                        peak_velocity = peak_velocity_px * PIXEL_TO_METER  # m/s
                        tpv = rep_t[max_idx] - rep_t[0]
                        rep_metrics.append((peak_velocity, tpv))

                    current_rep_ys = []
                    current_rep_ts = []

    cap.release()

    if rep_metrics:
        pvs, tpvs = zip(*rep_metrics)
        max_pv = max(pvs)
        max_tpv = tpvs[pvs.index(max_pv)]
        return round(max_pv, 2), round(max_tpv, 2), reps, round(timestamps[-1], 2) if timestamps else 0.0
    else:
        return 0.0, 0.0, reps, round(timestamps[-1], 2) if timestamps else 0.0


if __name__ == "__main__":
    all_metrics = []

    for video_file in sorted(VIDEO_DIR.glob("*.mp4")):
        print(f"\n📹 Processing video file: {video_file.name}")
        try:
            pv, tpv, reps, duration = extract_metrics(video_file)
            print(f"🎯 {video_file.name} → PV: {pv:.2f} m/s, TPV: {tpv:.2f}s, Reps: {reps} ({duration:.2f}s)")

            all_metrics.append({
                "video": video_file.name,
                "PV (m/s)": pv,
                "TPV (s)": tpv,
                "Reps": reps,
                "Duration (s)": duration
            })

        except Exception as e:
            print(f"⚠️ Error processing {video_file.name}: {e}")

    # Save results to CSV
    if all_metrics:
        df = pd.DataFrame(all_metrics)
        OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUTPUT_CSV, index=False)
        print(f"\n✅ Metrics saved to {OUTPUT_CSV}")
