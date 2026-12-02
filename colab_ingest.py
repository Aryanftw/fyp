"""
colab_ingest.py — Run this on Colab AFTER detect.py finishes.

It reads output/violations_log.csv and POSTs each row to your
ngrok backend at /api/ingest/frame so the dashboard shows live data.

Usage (Colab cell):
    BACKEND_URL = "https://reopen-spookily-woof.ngrok-free.dev"
    !python colab_ingest.py --url {BACKEND_URL} --limit 50
"""

import argparse
import csv
import json
import sys
import time
import urllib.request
import urllib.error

# ── defaults ───────────────────────────────────────────────────────────────
DEFAULT_URL  = "https://reopen-spookily-woof.ngrok-free.dev"
DEFAULT_CSV  = "output/violations_log.csv"
DEFAULT_USER = "admin"
DEFAULT_PASS = "admin123"


def login(base: str, username: str, password: str) -> str:
    """POST /api/auth/login → returns JWT token."""
    url  = f"{base}/api/auth/login"
    data = f"username={username}&password={password}".encode()
    req  = urllib.request.Request(url, data=data,
                                  headers={
                                      "Content-Type": "application/x-www-form-urlencoded",
                                      "ngrok-skip-browser-warning": "true",
                                  })
    with urllib.request.urlopen(req, timeout=15) as r:
        body = json.loads(r.read())
    token = body.get("access_token", "")
    print(f"[OK] Logged in as {username}")
    return token


def ingest_row(base: str, token: str, row: dict):
    """POST one violation row to /api/ingest/frame."""
    payload = {
        "camera_id":          int(row.get("camera_id") or 1),
        "violation_type":     row.get("violation_type", ""),
        "plate_text":         row.get("plate_text", ""),
        "helmet_count":       int(row.get("helmet_count") or 0),
        "face_count":         int(row.get("face_count") or 0),
        "valid_helmet_count": int(row.get("valid_helmet_count") or 0),
        "unhelmeted_count":   int(row.get("unhelmeted_count") or 0),
        "confidence":         float(row.get("confidence") or 0.0),
        "model_version":      row.get("model_version", "indian-1"),
        "evidence_image":     row.get("violation_image", ""),
        "plate_image":        row.get("plate_image", ""),
    }
    data = json.dumps(payload).encode()
    req  = urllib.request.Request(
        f"{base}/api/ingest/frame", data=data,
        headers={
            "Content-Type":  "application/json",
            "Authorization": f"Bearer {token}",
            "ngrok-skip-browser-warning": "true",
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        print(f"  [!] HTTP {e.code}: {e.read().decode()[:120]}")
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url",      default=DEFAULT_URL)
    p.add_argument("--csv",      default=DEFAULT_CSV)
    p.add_argument("--user",     default=DEFAULT_USER)
    p.add_argument("--password", default=DEFAULT_PASS)
    p.add_argument("--limit",    type=int, default=50,
                   help="max rows to ingest (keep ~50 for demo, -1 = all)")
    p.add_argument("--delay",    type=float, default=0.1)
    args = p.parse_args()

    base = args.url.rstrip("/")
    print(f"\nIngesting violations -> {base}\n")

    token = login(base, args.user, args.password)

    try:
        with open(args.csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except FileNotFoundError:
        print(f"[FAIL] CSV not found: {args.csv}  — run detect.py first")
        sys.exit(1)

    total = len(rows)
    limit = args.limit if args.limit > 0 else total
    rows  = rows[:limit]
    print(f"CSV: {total} rows total, ingesting {len(rows)}\n")

    ok = 0
    for i, row in enumerate(rows, 1):
        result = ingest_row(base, token, row)
        if result:
            print(f"  [{i}/{len(rows)}] OK  id={result.get('id')}  "
                  f"{result.get('violation_type',''):<22} plate={result.get('plate_text','') or '(none)'}")
            ok += 1
        else:
            print(f"  [{i}/{len(rows)}] FAIL")
        if args.delay > 0:
            time.sleep(args.delay)

    print(f"\nDone: {ok}/{len(rows)} ingested.")
    print(f"Dashboard: {base}/dashboard/  (login: admin / admin123)")


if __name__ == "__main__":
    main()
