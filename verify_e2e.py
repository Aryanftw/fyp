"""One-command end-to-end verifier for the traffic-violation project.

Usage (from the repo root, venv active):

    python verify_e2e.py --video video-2.mp4            # tests + video + CSV checks
    python verify_e2e.py --video video-2.mp4 --backend  # also boot API + health/login
    python verify_e2e.py                                # tests only (fast)

Prints a compact PASS/FAIL table and exits non-zero if anything failed.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
CSV_FIELDS = [
    "timestamp", "run_id", "frame_id", "track_id", "violations",
    "plate_text", "plate_status", "plate_conf", "helmet_count", "face_count",
    "valid_helmet_count", "unhelmeted_count", "confidence", "model_version",
    "camera_id", "violation_image", "plate_image",
]
TESTS = [
    "tests/test_box_utils.py",
    "tests/test_violation_logic.py",
    "tests/test_plate_utils.py",
    "tests/test_ocr_night_p2.py",
    "tests/test_evaluate.py",
    "tests/test_tracker.py",
    "tests/test_deferred_logging.py",
]

results = []


def record(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"[{' OK ' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return ok


def run(cmd, timeout=1800):
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    env = dict(os.environ)
    # Windows consoles/pipes default to cp1252; force UTF-8 so test output
    # containing ✓/✗ doesn't crash the child's print().
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace",
                          timeout=timeout, env=env)


def pick_model(explicit=None):
    candidates = [explicit] if explicit else []
    candidates += [
        "training/runs/detect/indian-model-2v640/best.pt",
        "training/runs/detect/indian_model/weights/best.pt",
    ]
    for c in candidates:
        if c and (ROOT / c).exists():
            return str(ROOT / c)
    return None


def check_deps():
    try:
        import cv2, numpy, torch  # noqa: F401
        record("Python deps (cv2, numpy, torch)", True)
    except Exception as e:
        record("Python deps (cv2, numpy, torch)", False, f"{type(e).__name__}: {e}")


def check_tests():
    for t in TESTS:
        p = ROOT / t
        if not p.exists():
            record(f"test file {t}", False, "missing")
            continue
        try:
            out = run([PY, t], timeout=600)
        except Exception as e:
            record(t, False, f"{type(e).__name__}: {e}")
            continue
        tail = (out.stdout or "").strip().splitlines()
        last = tail[-1] if tail else ""
        ok = out.returncode == 0 and "passed" in last.lower()
        record(t, ok, last or (out.stderr or "")[-120:])


def validate_csv(csv_path):
    if not csv_path.exists():
        record("CSV exists", False, str(csv_path))
        return
    with open(csv_path, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    record("CSV canonical 17-col header", header == CSV_FIELDS,
           f"got {len(header)} cols")
    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    record("CSV has rows", len(rows) > 0, f"{len(rows)} rows")
    bad = [r for r in rows
           if re.search(r"helmet|riding|mobile", (r.get("plate_text") or ""),
                        re.I)]
    record("No violation text in plate_text", not bad, f"{len(bad)} bad rows")
    statuses = {r.get("plate_status") or "" for r in rows}
    record("plate_status values sane", statuses <= {"confirmed", "unreadable", ""},
           str(sorted(statuses)))


def check_dedup(csv_path):
    """Once-per-track dedup: no (track_id, violation) pair may repeat."""
    if not csv_path.exists():
        record("Dedup check", False, "CSV missing")
        return
    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    pairs = {}
    for r in rows:
        tid = (r.get("track_id") or "").strip()
        if not tid:
            continue
        for v in re.split(r"\s*\|\s*", r.get("violations") or ""):
            if v:
                pairs[(tid, v)] = pairs.get((tid, v), 0) + 1
    dups = sum(c - 1 for c in pairs.values() if c > 1)
    record("No duplicate track/violation rows", dups == 0,
           f"{dups} duplicates across {len(pairs)} pairs")


def check_video(video, model, out_dir):
    v = Path(video)
    if not v.is_absolute():
        v = ROOT / v
    if not v.exists():
        record("Video file", False, str(v))
        return
    if not model:
        record("Model weights", False, "best.pt not found")
        return
    out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    # A previous run must not contaminate the CSV/dedup check.
    for stale in ("violations_log.csv", "profile.json",
                  "annotated_output.mp4"):
        try:
            (out_dir / stale).unlink()
        except FileNotFoundError:
            pass
    cmd = [PY, "detect.py", "--source", str(v), "--model", model,
           "--frame_skip", "1", "--ocr_every", "10", "--crop_imgsz", "640",
           "--profile", "--output_dir", str(out_dir)]
    try:
        p = run(cmd, timeout=3600)
    except subprocess.TimeoutExpired:
        record("Video run", False, "timed out (>1 h)")
        return
    ok = p.returncode == 0 and "DONE" in (p.stdout or "")
    tail = (p.stdout or "").strip().splitlines()
    elapsed_line = next((l for l in tail if "Time elapsed" in l), "")
    record("Video run", ok, elapsed_line or (p.stderr or "")[-160:])
    record("Annotated video saved",
           (out_dir / "annotated_output.mp4").exists())
    prof = out_dir / "profile.json"
    record("profile.json written", prof.exists())
    if prof.exists():
        try:
            d = json.loads(prof.read_text())
            print("       profile:", {k: d.get(k) for k in
                  ("elapsed_s", "detect_all_s", "process_s", "write_s", "other_s")})
            ocr = d.get("ocr", {})
            print("       ocr    :", {k: ocr.get(k) for k in
                  ("read_calls", "read_secs", "paddle_calls",
                   "parseq_calls", "parseq_images")})
        except Exception as e:
            record("profile.json parse", False, f"{type(e).__name__}")
    validate_csv(out_dir / "violations_log.csv")
    check_dedup(out_dir / "violations_log.csv")


def check_backend(video=None):
    port = 8011
    base = f"http://127.0.0.1:{port}"
    log = ROOT / "output" / "uvicorn_verify.log"
    (ROOT / "output").mkdir(exist_ok=True)
    fh = open(log, "w")
    proc = subprocess.Popen([PY, "-m", "uvicorn", "backend.main:app",
                             "--host", "127.0.0.1", "--port", str(port)],
                            cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    try:
        up = False
        for _ in range(60):
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    up = r.status == 200
                    if up:
                        break
            except Exception:
                time.sleep(1)
        record("Backend /health", up, f"see {log}")
        if not up:
            return
        data = urllib.parse.urlencode(
            {"username": "admin", "password": "admin123"}).encode()
        req = urllib.request.Request(
            base + "/api/auth/login", data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"})
        with urllib.request.urlopen(req, timeout=10) as r:
            tok = json.load(r).get("access_token")
        record("Login admin/admin123", bool(tok))
        with urllib.request.urlopen(base + "/api/violations", timeout=10) as r:
            record("GET /api/violations", r.status == 200)
    except Exception as e:
        record("Backend smoke", False, f"{type(e).__name__}: {e}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        fh.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="clip to run through detect.py")
    ap.add_argument("--model", help="weights path (auto-detected if omitted)")
    ap.add_argument("--out", default="output/e2e_verify")
    ap.add_argument("--backend", action="store_true",
                    help="boot uvicorn, check /health + login + /api/violations")
    args = ap.parse_args()

    print("=" * 64)
    print(" END-TO-END VERIFY")
    print("=" * 64)
    check_deps()
    check_tests()
    if args.video:
        check_video(args.video, pick_model(args.model), args.out)
    if args.backend:
        check_backend(args.video)

    fails = [r for r in results if not r[1]]
    print("\n" + "=" * 64)
    print(f" {len(results) - len(fails)}/{len(results)} checks passed")
    if fails:
        print(" FAILED:")
        for name, _, detail in fails:
            print(f"   - {name} ({detail})")
        print("=" * 64)
        sys.exit(1)
    print(" ALL GREEN")
    print("=" * 64)


if __name__ == "__main__":
    main()
