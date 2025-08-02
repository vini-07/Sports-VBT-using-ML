import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from pathlib import Path

# 📁 Constants and paths
VIDEO_DIR = Path("datasets/testing")
ATHLETE_CSV = Path("results/athlete.csv")
OUTPUT_CSV = Path("results/athlete_metrics_combined.csv")
CONFIDENCE_THRESHOLD = 0.2
CUMULATIVE_REP_THRESHOLD = 30
REP_COOLDOWN_FRAMES = 10
PIXEL_TO_METER = 0.00167  # Approx conversion factor

# 📦 Load model
print("📦 Loading YOLO model...")
model = YOLO("models/barbell_yolov8.pt")
print("✅ YOLO model loaded successfully")

# 📋 Load athlete metadata
def load_athlete_data():
    df = pd.read_csv(ATHLETE_CSV)
    df.columns = df.columns.str.strip()
    df['video'] = df['video'].str.strip()
    return df

# 📊 Extract metrics from video
def extract_metrics(video_path):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_idx, reps = 0, 0
    in_lift = False
    lift_start_y = None
    last_rep_frame = -REP_COOLDOWN_FRAMES
    current_rep_ys, current_rep_ts, rep_metrics, timestamps = [], [], [], []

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
            else:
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
                        peak_velocity = peak_velocity_px * PIXEL_TO_METER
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

# 🚀 Main comparison logic
if __name__ == "__main__":
    df_athletes = load_athlete_data()

    # Load already processed video names
    existing_videos = set()
    if OUTPUT_CSV.exists():
        df_existing = pd.read_csv(OUTPUT_CSV)
        existing_videos = set(df_existing['video'].str.strip())

    new_rows = []

    for video_file in sorted(VIDEO_DIR.glob("*.mp4")):
        video_name = video_file.name.strip()
        if video_name in existing_videos:
            print(f"⏩ Skipping already processed video: {video_name}")
            continue

        print(f"\n📹 Processing video file: {video_name}")
        try:
            pv, tpv, reps, duration = extract_metrics(video_file)
            metadata = df_athletes[df_athletes["video"] == video_name].iloc[0]

            row = {
                "video": video_name,
                "athlete": metadata["athlete"],
                "weight_kg": metadata["weight_kg"],
                "height_cm": metadata["height_cm"],
                "age": metadata["age"],
                "peak_velocity": pv,
                "time_to_peak_velocity": tpv,
                "reps": reps,
                "duration_s": duration
            }
            new_rows.append(row)

        except Exception as e:
            print(f"⚠️ Error processing {video_name}: {e}")

    if new_rows:
        df_new = pd.DataFrame(new_rows)
        if OUTPUT_CSV.exists():
            df_existing = pd.read_csv(OUTPUT_CSV)
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
        else:
            df_combined = df_new
        df_combined.to_csv(OUTPUT_CSV, index=False)
        print(f"\n💾 Saved updated results to {OUTPUT_CSV}")
    else:
        print("\n✅ No new videos processed.")

