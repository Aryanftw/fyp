"""
utils/night.py
==============
Night / adverse-weather handling (ROADMAP §8, D23).

cv2-only, no extra deps. All helpers pure-ish + never raise so the
pipeline can call them per-frame without risk.

- brightness(frame): mean V-channel 0-255
- is_night(frame, thresh=60): brightness gate
- enhance_frame(frame, mode='auto'): CLAHE LAB + gamma + denoise;
  mode 'off' = passthrough, 'on' = always enhance,
  'auto' = enhance only when is_night()
- dehaze_lite(frame): cheap contrast stretch for fog/rain (CLAHE + unsharp)
"""
import cv2
import numpy as np


def brightness(frame: np.ndarray) -> float:
    try:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        return float(np.mean(hsv[:, :, 2]))
    except Exception:
        return 128.0


def is_night(frame: np.ndarray, thresh: float = 60.0) -> bool:
    return brightness(frame) < thresh


def enhance_frame(frame: np.ndarray, mode: str = "auto", thresh: float = 60.0) -> np.ndarray:
    """Enhance low-light frames. mode: off|on|auto. Never raises."""
    try:
        if mode == "off":
            return frame
        if mode == "auto" and not is_night(frame, thresh):
            return frame
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
        out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
        lut = np.array([((i / 255.0) ** 0.75) * 255 for i in range(256)], np.uint8)
        out = cv2.LUT(out, lut)
        return cv2.bilateralFilter(out, 3, 40, 40)
    except Exception:
        return frame


def dehaze_lite(frame: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Cheap fog/rain lift: CLAHE + unsharp mask blend. Never raises."""
    try:
        enh = enhance_frame(frame, mode="on")
        blur = cv2.GaussianBlur(enh, (0, 0), 2.0)
        sharp = cv2.addWeighted(enh, 1.0 + strength, blur, -strength, 0)
        return sharp
    except Exception:
        return frame
