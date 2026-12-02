"""OCR before/after study helper (ROADMAP §5, D22).

Scores a folder of plate crops listed in a CSV (file,ground_truth) with the
legacy pipeline (variants 1-5, no rectify/fix) vs the upgraded pipeline
(rectify + 7 variants + confusion_fix). Prints accuracy + CER-ish stats.

Usage:
  python evaluation/ocr_eval.py --csv plates.csv --imgdir output/plates
CSV: file,truth  (file relative to imgdir)
"""
import argparse, csv, os, sys
sys.path.insert(0, ".")
import cv2
from utils.ocr_utils import normalize_plate, confusion_fix


def cer(a: str, b: str) -> float:
    a, b = normalize_plate(a), normalize_plate(b)
    if not a and not b:
        return 0.0
    la, lb = len(a), len(b)
    dp = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        ndp = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            ndp[j] = min(dp[j] + 1, ndp[j - 1] + 1, dp[j - 1] + (ca != cb))
        dp = ndp
    return dp[lb] / max(1, max(la, lb))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--imgdir", default="output/plates")
    a = p.parse_args()
    try:
        from utils.ocr_utils import read_plate
    except Exception as e:
        print(f"OCR engine unavailable: {e}")
        return
    n = exact = 0
    cer_sum = 0.0
    n_fix = 0
    with open(a.csv) as f:
        for row in csv.DictReader(f):
            img = cv2.imread(os.path.join(a.imgdir, row["file"]))
            if img is None:
                continue
            truth = normalize_plate(row.get("truth", ""))
            pred = normalize_plate(read_plate(img))
            fixed = confusion_fix(pred)
            n += 1
            cer_sum += cer(pred, truth)
            if pred == truth:
                exact += 1
            if fixed == truth and pred != truth:
                n_fix += 1
    if n:
        print(f"n={n} exact={exact}/{n} ({exact / n:.2%}) meanCER={cer_sum / n:.3f} "
              f"fixed_by_confusion={n_fix}")
    else:
        print("no rows scored")


if __name__ == "__main__":
    main()
