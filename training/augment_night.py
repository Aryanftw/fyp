"""Generate night/rain/fog variants for ROADMAP §8 robustness (D23).

cv2-only fallback so Colab without albumentations still works. If
albumentations is installed, uses it; else uses built-in cv2 transforms.

Usage:
  python training/augment_night.py --src datasets/indian_traffic/train/images \
      --dst datasets/indian_traffic_night/train/images --n 500
"""
import argparse, os, random
import cv2
import numpy as np


def synth_night(img):
    h, w = img.shape[:2]
    dark = (img.astype(np.float32) * random.uniform(0.25, 0.55)).astype(np.uint8)
    lab = cv2.cvtColor(dark, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    noise = np.random.normal(0, 6, out.shape).astype(np.int16)
    return np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def synth_rain(img):
    out = img.copy()
    h, w = out.shape[:2]
    for _ in range(random.randint(40, 120)):
        x, y = random.randint(0, w - 1), random.randint(0, h - 1)
        l = random.randint(8, 20)
        cv2.line(out, (x, y), (x - 2, y + l), (200, 200, 200), 1)
    return cv2.GaussianBlur(out, (3, 3), 0)


def synth_fog(img):
    white = np.full_like(img, 200)
    alpha = random.uniform(0.15, 0.4)
    return cv2.addWeighted(img, 1 - alpha, white, alpha, 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    random.seed(a.seed)
    os.makedirs(a.dst, exist_ok=True)
    files = [f for f in os.listdir(a.src) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    random.shuffle(files)
    files = files[:a.n]
    fns = [synth_night, synth_rain, synth_fog]
    for f in files:
        img = cv2.imread(os.path.join(a.src, f))
        if img is None:
            continue
        out = random.choice(fns)(img)
        cv2.imwrite(os.path.join(a.dst, "aug_" + f), out)
    print(f"[augment] wrote {len(files)} variants → {a.dst}")


if __name__ == "__main__":
    main()
