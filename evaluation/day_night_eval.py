"""Day vs night detection comparison (ROADMAP §8.3, D23).

Compares violation-yield + OCR-confirmed rate on a day clip vs a night
(or synthetically darkened) clip using the current pipeline in
no-save/video-off spirit. Lightweight: counts bikes/violations/plates,
does NOT need ground truth — documents the enhance_frame() delta.

Usage:
  python evaluation/day_night_eval.py --model <best.pt> --day <day.mp4> --night <night.mp4>
  python evaluation/day_night_eval.py --model <best.pt> --day <day.mp4> --night <day.mp4> --synth-night
"""
import argparse, sys
sys.path.insert(0, "training")
from arch.custom_modules import register_custom_modules
register_custom_modules()
import cv2
from detection.model_inference import Models
from detection.motorcycle_pipeline import process_motorcycle
from utils.night import enhance_frame
from utils.ocr_utils import validate_plate


def run(source, models, night_mode, max_frames=150, synth_night=False):
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    bikes = viols = confirmed = 0
    n = 0
    while n < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        n += 1
        if synth_night:
            frame = (frame.astype(float) * 0.35).astype("uint8")
        frame = enhance_frame(frame, mode=night_mode)
        for i, d in enumerate(models.detect_bikes(frame)):
            bikes += 1
            out = process_motorcycle(frame, d.box, models, n, i, annotated_frame=frame)
            if out["has_violation"]:
                viols += 1
                if validate_plate(out["plate_text"]) == "confirmed":
                    confirmed += 1
    cap.release()
    return {"frames": n, "bikes": bikes, "violations": viols,
            "ocr_confirmed": confirmed,
            "yield_per_bike": round(viols / max(1, bikes), 3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--day", required=True)
    p.add_argument("--night", required=True)
    p.add_argument("--synth-night", action="store_true")
    p.add_argument("--max-frames", type=int, default=150)
    a = p.parse_args()
    models = Models(model_path=a.model)
    for mode in ("off", "auto"):
        d = run(a.day, models, mode, a.max_frames)
        nn = run(a.night, models, mode, a.max_frames, synth_night=a.synth_night)
        print(f"[mode={mode}] DAY {d} | NIGHT {nn}")


if __name__ == "__main__":
    main()
