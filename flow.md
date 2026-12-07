# Program Flow — Traffic Violation Detection (full project)

> Single source of truth for how the codebase flows. Read this before touching any code.
> Since 2026-09-11: single Indian-traffic model (nc=6). Dual helmet+face pipeline retired.
> Since 2026-09-26: OCR upgrade (D22) + night mode (D23) + live hub (D24) + polish/P2 (D25/D26).

## 1. Big picture (30 seconds)

```
Input (video file / webcam / single image)
  → night enhance (auto-gated V<60, CLAHE-LAB + gamma, --dehaze opt)
   → detect bikes in full frame                (indian model, conf 0.20 + fallback ×0.4, NMS 0.45, imgsz 832)
   → per bike: pad + crop (12%)
       → detect in crop (ONE forward pass)      (helmet/nohelmet/plate ~0.10, triple ~0.20)
       → cross-class helmet NMS (0.50) + rider-region gate on bare heads
       → triple gate: IoU ≥0.45 vs bike + area ≥0.35× bike
      → NMS stacked heads (0.30)
      → rule check                            (violation_logic.py, pure python)
      → if violation: OCR plate               (EasyOCR, rectify + 7 variants + confusion_fix → (text,conf,status))
  → draw boxes + banner → save video frame
  → if violation: hold snapshot until a plausible plate (deferred, D36; --no_dedup = immediate per frame)
      → default: ViolationLogger → output/violations/*.jpg + violations_log.csv
      → with --use_db: backend DBLogger → SQLite + output/backend_evidence/ + CSV compat

Backend (ROADMAP 3.2 + P2, no Docker):
  FastAPI (uvicorn backend.main:app) + SQLite default (native Postgres via DATABASE_URL)
  + optional native Redis search cache (REDIS_URL, fail-open) + local evidence dir
  POST /api/ingest/frame (publishes live event + watchlist check) | GET /api/violations{?plate,type,camera,since,until,fuzzy,max_dist} (cached 30s)
  GET /api/violations/{id} | PATCH /api/violations/{id}/verify (officer + notify + live event)
  POST /api/challans (verified-only; fines 1000/2000/1500 + notify + live event) | GET /api/challans (+PATCH status) | GET /api/challans/{id}/pdf (multi-line + QR placeholder)
  GET /api/analytics/summary | POST /api/live/publish/{camera_id} | GET /api/live/status/{camera_id} | WS /api/ws/live/{camera_id} (history replay + stream)
  P2: POST /api/citizen/report (open) + GET/PATCH /api/citizen/reports | GET/POST/DELETE /api/watchlist (+/check) | GET /api/reid/trail?plate= | GET /api/summary/timeline | GET /api/i18n?lang= | GET /api/research/agreement
  JWT roles: admin > officer > viewer. Seed admin/admin123 on first run.
  /health → {ok, db: sqlite|postgres, redis: on|off}

Dashboard (ROADMAP 4 + P2, static SPA at /dashboard/): Live (WS + 8s poll fallback, ws badge) | Violations | Search (plate/type/camera/date + fuzzy toggle) | Challans | Analytics | Citizen (upload + list) | Watchlist (CRUD + ReID trace).
```

Entries:

| Entry | File | Use |
|---|---|---|
| Video / webcam loop | `detect.py` + `detection/runner.py` | Real runs. `--model` single weights, `--use_db`, `--camera_id`, `--model_version` (default `indian-1`), `--night auto\|on\|off`, `--dehaze`, `--tracker bytetrack\|iou\|none`, `--log_mode deferred\|immediate`, `--plate_log_conf`, `--pending_ocr_every`, `--max_snapshots`, `--drop_no_plate`, `--no_dedup`. |
| Single image | `test_image.py` | Quick check. `--model`, `frame_id=0`, saves `test_result.jpg`. |
| Raw model dump | `debug_test.py` | Bypass pipeline, print all boxes at `conf=0.01`. `--model --image --conf`. |
| GPU check | `test.py` | `torch.cuda` sanity check only (CPU-safe). |
| Model info | `check_models.py` | `YOLO().info()`. `--model`, `--skip_missing`. |
| Train | `training/train_indian_model.py` | Single model, nc=6. From `training/`: `--data ../datasets/indian_traffic/data.yaml`. |
| Night synth | `training/augment_night.py` | `--src …/train/images --dst …_night/train/images --n 500` (night/rain/fog). |
| Evaluate | `training/evaluate_models.py` | `--model --data`, per-class mAP table. |
| Day/night eval | `evaluation/day_night_eval.py` | `--model --day --night [--synth-night]`, yield + OCR-confirmed split. |
| OCR eval | `evaluation/ocr_eval.py` | `--csv plates.csv --imgdir output/plates`, exact + CER + confusion-fix count. |
| API server | `backend/main.py` | `uvicorn backend.main:app --reload`. SQLite file `violations.db`, no Docker. |

## 2. Step-by-step flow

### Step 0 — Startup (`detect.py:main` / `test_image.py:main`)
1. Parse CLI args (`--model`, `--source`, `--conf*`, `--frame_skip`, `--show`, `--use_db`, `--camera_id`, `--model_version`, `--night`, `--dehaze`, `--night_thresh`).
2. `register_custom_modules()` then `Models(model_path, conf, conf_helmet, conf_nohelmet, conf_triple, conf_mobile, conf_plate)` — single YOLO load, `FileNotFoundError` with train hint if missing. Raw names normalized (`_norm`: lowercase, typo-tolerant).
3. Logger: default `ViolationLogger(output_dir)`; with `--use_db`: `DBLogger(camera_id, model_version)`.
4. `cv2.VideoCapture` + `VideoWriter` unless `--no_save_video`/bad size. Headless-safe GUI teardown.
5. Night pre-pass per frame: `is_night()` counter + `enhance_frame(mode)` + optional `dehaze_lite()` (D23, fail-open).

### Step 1 — Bike detection (full frame)
- `detection/model_inference.py:Models.detect_bikes` — model at `conf` (0.30), keep `BIKE_CLASSES={bike,…}`, `_nms(0.45)`. Full-frame coords. (`detect_motorcycles` alias retained.)

### Step 2 — Per-bike crop
- `process_motorcycle(frame, moto_box, ..., annotated_frame, triple_iou_thresh=0.20, **legacy)` — legacy kwargs (face/min_moto) warn-ignored.
- `pad_box(0.12)`, clean `frame` for detection/crop/OCR, `annotated_frame` canvas for drawing.

### Step 3 — Detect everything in crop (one forward pass)
- `detect_in_crop` (single `_run` at lowest threshold, then per-class cutoffs + NMS 0.30). Old per-class methods kept for compat. Cross-class helmet/nohelmet resolution (IoU 0.50) inside.

### Step 4 — Violation logic (pure, no CV)
- `check_violations(helmet_boxes, nohelmet_boxes, triple_boxes, mobile_boxes, crop_h, crop_w, bike_box_crop, triple_iou_thresh=0.20)`.
- **No Helmet:** any `without helmet` box in the rider region (top-75%, ≥2% h, ≤35% w) → fires. Bottom blobs (tail-lights) ignored.
- **Triple Riding:** triple box counts only if `iou(triple, bike) >= 0.45` AND `area(triple) >= 0.35 × area(bike)` (rejects neighbour-bike slivers).
- **Mobile Use:** any `mobile_boxes` → fires (P1 bonus class).
- `_is_rider_region` (top-75%, ≥2% h, ≤35% w) kept for `valid_helmet_count` display only.
- Returns `ViolationResult(violations, helmet_count, face_count=0, unhelmeted_count, valid_helmet_count, nohelmet_count, triple_count, mobile_count)`.

### Step 5 — Plate OCR (only if violation)
- Best-conf plate → full-frame coords → `pad_box(0.05)` → clean-frame crop → `read_plate_with_conf` (rectify + bounded upscale + 7 variants, allowlist, conf>0.1, confusion_fix, `<4 chars` or `<2 alnum` → `""`, status via `validate_plate`). Singleton reader. `read_plate()` compat wrapper returns text only.

### Step 6 — Drawing
- Bike red/orange + `⚠ …` label; helmets green, bare heads red-orange, triple deep-red, mobile orange, plate magenta; banner + frame counter. Annotated crop sliced for evidence.

### Step 7 — Logging / evidence
- CSV: `violations/…_violation.jpg`, `plates/…_plate.jpg`, row with raw + valid/unhelmeted (posix). `[LOG]`.
- DB: SQLite row (`track_id` = persistent ByteTrack id; `model_version`; `plate_status`) + evidence via `storage.py` + CSV compat. `[DBLOG]`. Ingest also checks watchlist + publishes live event (D24/D26).
- Dedup: one row per `(track_id, violation)`; later sharper OCR reads patch the emitted row (D35).
- Deferred (D36): violating snapshots wait for a plausible plate (`--plate_log_conf`, default 0.50), then the frame nearest the plate read is written; pending tracks OCR every `--pending_ocr_every` frames. At track end, flush a blank row or drop it with `--drop_no_plate`. `--no_dedup` forces immediate per-frame rows.

### Step 8 — Loop / writer
- Shared `detection/runner.py` for CLI + backend; every `frame_skip`-th frame; night-flagged count in summary; boxes stack per frame; writer + `--show`; div-zero-guarded summary.

### Step 9 — Backend API (no Docker)
- Per Step-9 block above. Challan fines: No Helmet ₹1000 / Triple Riding ₹2000 / Mobile Use ₹1500. PDF multi-line + QR placeholder (D25); notify console + Telegram fail-open; fuzzy search `?fuzzy&max_dist` (D25); live hub publish/status + WS stream (D24); P2 citizen/watchlist/ReID/summary/i18n/research (D26).

### Step 10 — Dashboard (static SPA at /dashboard/)
- Login (JWT) → Live (hero + strip + cameras + pause + WS live with 8s poll fallback, ws badge) | Violations (cards → modal verify/correct/challan) | Search (+fuzzy toggle) | Challans (PDF, paid/contested) | Analytics (type/status/hour + 5-KPI strip incl. Mobile) | Citizen (upload + review list) | Watchlist (CRUD + check + ReID trace).

## 3. Supporting modules

| Module | Role | Test |
|---|---|---|
| `utils/box_utils.py` | `overlap_ratio` (legacy), `iou` (triple association), `pad_box`, `translate_box` | `tests/test_box_utils.py` |
| `utils/ocr_utils.py` | `rectify_plate`, `enhance_lowlight`, `normalize/confusion_fix/validate`, `read_plate_with_conf` (7 variants) | `tests/test_ocr_night_p2.py` |
| `utils/night.py` | `brightness/is_night/enhance_frame/dehaze_lite` (auto-gated) | `tests/test_ocr_night_p2.py` |
| `backend/live.py` | in-process WS hub (queues + history) | — |
| `backend/notify.py` | console + Telegram fail-open | — |
| `backend/pdfutil.py` | Levenshtein/fuzzy + multi-line challan PDF | `tests/test_ocr_night_p2.py` |
| `backend/routers/p2.py` | citizen/watchlist/ReID/summary/i18n/research | — |
| `training/arch/custom_modules.py` | `PConv`, `C2f_FasterNet`, `LSCD_Detect`; `register_custom_modules()`. ADown native. | — |
| `training/arch/enhanced_indian.yaml` | nc=6 single-model arch (helmet/face YAMLs retired but kept) | — |
| `training/train_indian_model.py` | Train on `datasets/indian_traffic/data.yaml` (6390 train / 268 valid / 266 test) | — |
| `training/augment_night.py` | cv2 night/rain/fog synth for §8 | — |
| `training/evaluate_models.py` | `--model --data`, P/R/mAP + per-class AP | — |
| `evaluation/` | model CM (`--model --data`); violation CM (`--model`, +mobile_use column); template; `day_night_eval.py`; `ocr_eval.py` | — |
| `backend/` | FastAPI + SQLite + local evidence + JWT + challans + P2 | `tests/test_backend_32.py` |

## 4. Coordinate-system rule (most common bug source)

- In-crop detections are **crop-relative**. `translate_box(box, cx1, cy1)` before drawing/saving. `moto_box` stays full-frame. Never detect on the annotated canvas. `bike_box_crop` = moto_box shifted by `(-cx1, -cy1)` for triple IoU.

## 5. Current limitations

1. No cross-frame tracking → duplicate rows per bike (ROADMAP 3.1 next).
2. Triple/mobile rely fully on detector (no temporal confirmation yet — 3.1 K-of-N will cover).
3. OCR upgraded (rectify + confusion fix) but still EasyOCR-bound on tiny/angled plates; PaddleOCR/PARSeq + real night retrain remain future.
4. Night enhance is preprocessing only (no night-trained weights yet); `using mobile` rare (~8% boxes) — watch its per-class AP.
5. Local SQLite/disk only, no Docker by decision; live hub in-process (single worker); multi-camera HLS still future.
