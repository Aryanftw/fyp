# Changelog

## 2026-12-04 — Dashboard delete-frame action
- Violation cards now expose a small **Delete** button. It confirms first, calls the existing officer-only `DELETE /api/violations/{id}` endpoint, removes the row + evidence files + dependent challans, updates KPIs/live grid, and refreshes the active view.
- Detail-modal delete remains available. Bumped static asset cache keys to `v=5` for `app.js` and `styles.css`.


## 2026-12-04 — Deferred plate-gated logging + collision-safe track IDs (D36)
- `detection/runner.py`: new deferred mode holds violating snapshots until a plausible plate is accepted (`--plate_log_conf`, default 0.50), then emits the violating frame nearest the plate-read frame. Pending tracks get faster OCR (`--pending_ocr_every`, default 2); `--max_snapshots` bounds memory. At track end/retirement, blank rows are flushed by default or dropped with `--drop_no_plate`. `--no_dedup` forces immediate per-frame logging.
- `detection/tracker.py`: `BikeTrack` keeps deferred snapshots, pending types, anchor proof frames, best accepted plate evidence, and flush state. `TrackManager` keeps retired-state tombstones so revived ByteTrack IDs reuse their logged/pending state; manual fallback IDs now use a negative namespace to avoid collisions with ByteTrack's positive IDs.
- CLI/backend/UI: added `--log_mode`, `--plate_log_conf`, `--pending_ocr_every`, `--max_snapshots`, `--drop_no_plate`; upload form adds **wait for readable plate** (default on) and **drop if no plate**. `/api/infer/video` accepts the corresponding form fields and returns plated/blank counts plus `defer_logging`.
- Tests: new `tests/test_deferred_logging.py` (6/6); tracker tests expanded to 8/8 (fallback ID namespace + retired-state revival); `verify_e2e.py` now cleans stale CSV/profile/video outputs before a video run and includes the new suite.
- Measured: `video-2.mp4 --frame_skip 4` — **11 rows, 6 plated, 5 explicit blanks, 0 duplicates**, 92.8 s; `test-video.mp4 --frame_skip 3` — deferred **2 rows** vs immediate **12**. Tests-only verifier **8/8**. Post-D36 full `frame_skip=1` attempt hit a local CUDA/OCR hang; pre-D36 full E2E remains 15/15.

## 2026-12-03 — Shared runner + ByteTrack + dedup + per-track eval (D35)
- New `detection/runner.py` (`RunnerConfig`, `probe_source`, `run_video`) now drives both `detect.py` and `backend/infer.py`; orphan helpers moved to `detection/orphans.py`, tracking/smoothing to `detection/tracker.py` (re-exported by `detect.py`).
- `detection/tracker.py`: `TrackManager` wraps Ultralytics' native **ByteTrack** (no extra inference) with persistent `track_id`; `--tracker {bytetrack,iou,none}` keeps the greedy-IoU fallback. `BikeTrack` retains majority-vote smoothing, carry-forward heads and plate consensus.
- Once-per-track dedup: one CSV/DB row per `(track_id, violation)`; `--no_dedup` restores per-frame rows. Later sharper OCR reads patch the emitted row (`ViolationLogger.update_plate`, `DBLogger.update_plate`) instead of adding duplicates.
- `evaluate.py`: `--group-by {auto,plate,track}`, per-track GT (`tracks` with frame spans), ID-first track matching + plate/frame fallback, `dedup` metrics, and `--init-gt --tracks` export. Auto falls back to plate grouping for old CSVs that stored `moto_idx` in `track_id`.
- `verify_e2e.py`: new `tests/test_tracker.py` (6/6) and a **no duplicate track/violation rows** check; evaluate tests now 14/14.
- Measured: multi-bike 120-frame clip 365 raw rows → **7 dedup rows / 0 duplicates**; full `video-2.mp4` 13 dedup rows / 18 tracks / **0 duplicates**, 3.8 fps (122.7 s). Generated `evaluation/ground_truth_tracks.json` (13 tracks, 6 plates — auto template, verify before citing).

> Updated on every change. Newest first. Format: `## YYYY-MM-DD — title` + bullets.

## 2026-12-02 — Clip-level evaluation harness (D34)
- New root `evaluate.py` (additive, no core changes): scores a `detect.py` run against a ground-truth JSON and reports plate **exact-match / CER / precision / recall / F1**, violation **per-type + micro P/R/F1**, and **latency** from `profile.json`.
- Modes: `--csv/--profile` scores an existing run; `--run --video` runs detect.py first; `--init-gt` builds a GT template from the most frequent confirmed plates.
- Ground truth is one JSON per clip (`plates: [{text, violations}]`, optional `expected_violation_types`, or a `{"videos": {...}}` wrapper). Writes `evaluation/outputs/eval_<clip>.json` + `.md`.
- Added `evaluation/ground_truth.json` seed for `video-2.mp4` (verify each plate) and `tests/test_evaluate.py` (9/9); wired into `verify_e2e.py` (now 6 suites, all green).
- Sample `video-2.mp4`: plates **3/3 exact, CER 0.000**, plate P/R/F1 **0.375/1.000/0.545** (5 additional confirmed plates counted spurious — GT currently lists only 3 bikes), latency **146.8 s / 3.19 fps / 1260 ms per OCR read**.

## 2026-12-02 — OCR fast path: recognition-only Paddle + track plate-lock (D33)
- Paddle full pipeline (det+rec) cost ~1.04 s/call; after D32 disabled PARSeq the 468-frame `video-2.mp4` took **592 s** (462 Paddle calls). Detection is redundant on tight plate crops/lines.
- `utils/ocr_utils.py`: added `get_paddle_rec()` / `_paddle_rec_read()` using `paddleocr.TextRecognition` (**recognition-only**, ~100–180 ms/line). `_ocr_core(crop, line=)` now rec-first on colour variants; `line=True` returns a single row immediately (two-line halves). Full `PaddleOCR` detect+rec kept as a **bounded** fallback (one variant, only when the rec read has <8 alnum).
- `read_plate_with_conf()` routes tall crops (`_looks_two_line`) straight to split→rec-per-row→`combine_lines`, avoiding a wasted full-crop read.
- Indian format upgrade: `STANDARD2_RE` (`AA00AA0000`) ranks highest, state-code validation rejects fake states (`IB88O4211`); 1–3-letter legacy series still valid (`MP04R7493`). Sticker gate now uses largest-bright-component + dark fraction.
- `detect.py`: `BikeTrack.plate_locked()` stops OCR for a track after 3+ agreeing reads, plausible plate, conf ≥ 0.82 (`--ocr_every 1` still disables it). `backend/infer.py` warmup loads the rec model.
- PARSeq is opt-in (`OCR_ENABLE_PARSEQ=1`, default off): it hallucinated plants with a constant 0.8 conf and caused a GPU device-side assert alongside YOLO.
- Results: `video-2.mp4` **592 s → 146.8 s** (3.2 fps), OCR 478.6 → 52.9 s, reads 82 → 42; `MP04ZR7493` correct. `verify_e2e.py --video video-2.mp4 --backend` **15/15 green**; upload smoke test HTTP 200 in 11.4 s.
- Tests: `test_plate_utils` 16/16, `test_box_utils` 7/7, `test_violation_logic` 9/9, OCR/night all pass.

## 2026-12-01 — Two-line Indian plates (D32)
- Two-row plates (`GJ01` / `AB1234`) were read as one row because Paddle lines were blindly joined in detector order and PARSeq (single-line) squashed both rows.
- New pure `utils/plate_utils.combine_lines()` merges OCR lines in every order (perms ≤3) and keeps the most plate-like result; `_paddle_read` now uses it (fixes bottom-first returns).
- `read_plate_with_conf()` two-line rescue: when the read is invalid and the crop is tall/narrow (`_looks_two_line`, aspect < 2.6), OCR overlapping top/bottom halves and recombine both orders. Readable single-row plates take the same fast path as before.
- Tests: `test_plate_utils` 14/14 (two-line order, reversed, and "IND"-strip drop cases) + `_looks_two_line` case in `test_ocr_night_p2`; `py_compile` clean.

## 2026-11-30 — Speed round 2: throttle all OCR + skip large-bike crop + profiler (D31)
- D30’s throttle only fired after a **valid** plate; on unreadable plates OCR still ran every frame (245 s → 195 s only). Now OCR is throttled per track regardless of validity (`--ocr_every`, default 10).
- Skip the per-bike crop YOLO pass when the bike is large (`--crop_skip_frac`, default 0.18 of frame short side) — full-frame 832 + merge covers it; small/distant bikes still get the upscaled crop pass.
- PARSeq capped to 3 variants (`PARSEQ_MAX_VARIANTS`, default 3); `OCR_DISABLE_PARSEQ=1` for fast mode.
- `detect.py --profile` prints per-stage seconds (detect_all / orphans / process(crop+OCR) / write) and OCR call/parseq counts.
- Tests still 7/7, 9/9, 10/10; `py_compile` clean.

## 2026-11-30 — Video-upload speed: OCR throttle + batched PARSeq + warmup (D30)
- Root cause of slow uploads: OCR ran on **every frame for every violating bike**, and PARSeq did **7 separate CPU forwards per plate** (one per preprocessing variant); the first request also paid YOLO + Paddle/PARSeq cold init.
- `utils/ocr_utils.py`: `_parseq_read_batch()` runs all variants in **one batched forward** (fallback to per-image on error); `read_plate_with_conf()` **skips PARSeq entirely** when the first engine already returns a valid plate with conf ≥ 0.55.
- Tracker throttling: `BikeTrack.last_ocr_frame`, `--ocr_every N` (default 10), and the same logic in `backend/infer.py` — once a track has a valid plate, OCR re-runs at most every N source frames. Export `ocr_every` on `POST /api/infer/video`.
- `detect_in_crop(..., imgsz=)` + pipeline `crop_imgsz`: per-bike crop passes can run at 640 while the full-frame pass stays 832 (upload endpoint defaults to 640; `crop_imgsz=0` = use `--imgsz`).
- `backend/infer.py` `warmup()` + startup thread in `backend/main.py` (disable with `INFER_WARMUP=0`) preloads YOLO/Paddle so the first upload isn't slower.
- Expected effect: readable plates go Paddle-only, OCR cost drops ~10× on long tracks, PARSeq forwards 7→1 when it is needed. `py_compile` clean; pure tests 7/7, 9/9, 10/10.

## 2026-11-30 — P0 plate accuracy: association + quality gate + canonical CSV (D29)
- New `utils/plate_utils.py` (pure, no cv2): `is_valid_plate` (standard + BH series), `format_score` (real plate ≈100 vs logo 0–40), `plate_geometry_ok`, `plate_bike_score`/`pick_associated_plate` (plate must sit in the lower bike region, not a neighbour), `levenshtein`, `plate_consensus` (sharpness+conf weighted, exact-majority then fuzzy; single read still returns).
- `utils/ocr_utils.py`: `validate_plate` BH-aware; `_pick_best`/`_parseq_read_variants` now rank **validity → format_score → length → conf** (a real plate with an OCR typo beats a longer watermark string); EasyOCR fallback when Paddle is missing/broken; new `plate_likeness()` colour gate (white/yellow/green bg, fail-open), `read_plate_checked(crop) → (text, conf, status, reason)` with geometry/colour/plausibility gates, and `ocr_engine_status()`/`ensure_ocr_engines()` startup report.
- `detection/motorcycle_pipeline.py`: plate detection now NMS'd, geometry-filtered and **associated to this bike** before OCR; OCR runs through `read_plate_checked`, rejected crops clear text/conf/crop/box (no more logo saved as a plate); `plate_sharpness`/`plate_reason` added to output. `--no_plate_gate` restores old max-conf behaviour exactly.
- `detection/model_inference.py`: plate NMS (IoU 0.45) in `detect_plates`/`_split`.
- Cross-frame consensus: `detect.py` `BikeTrack.update_plate` keeps up to 30 reads and logs the consensus plate; `backend/infer.py` mirrors it.
- CSV corruption fixed: one canonical 17-column `CSV_FIELDS` shared by `ViolationLogger` and `DBLogger`; `ensure_csv_header()` renames incompatible old logs to `*.legacy_<ts>` instead of interleaving rows (the `plate_text == "No Helmet"` bug). `DBLogger.save` tolerates legacy kwargs.
- `backend/infer.py`: `DEFAULT_MODEL` resolves `indian-model-2v640/best.pt` with a safe fallback (was pointing at the old `indian_model/weights` path).
- Tests: new `tests/test_plate_utils.py` (10 pure) + BH/`_pick_best` cases in `tests/test_ocr_night_p2.py`. `test_box_utils` 7/7, `test_violation_logic` 9/9, `test_plate_utils` 10/10 pass; all changed files `py_compile` clean.

## 2026-09-26 — Mobile out of scope (D27) + weights → indian-model-2v640
- `conf_mobile` default 0.25 → 1.0 (`Models`, `detect.py`, `test_image.py`); `detect_mobiles()` early-returns [] — no forward pass, no Mobile violations. Logic rule kept for compat (tests still pass).
- Backend `FINES` drops Mobile Use; frontend search dropdown + KPI strip drop Mobile (5th KPI now False +ve).
- `evalue_models.py --exclude-mobile` prints 5-class mean (0.880 on the 100-epoch 640 run vs 0.803 overall). `commands.txt` MODEL → `training/runs/detect/indian-model-2v640/best.pt`.
- Report number is 0.880 (bike .941 / plate .880 / triple .848 / with-helmet .837 / without-helmet .892); mobile 0.420 excluded as out-of-scope.
- Fix: `backend/main.py` now mounts `/output` (evidence jpgs) alongside `/static` — dashboard `<img>` cards were 404ing and showing "no image" even with real ingest.

## 2026-09-26 — OCR upgrade + night mode + live hub + polish + P2 lite
- OCR (D22): `utils/ocr_utils.py` — `rectify_plate()` quad warp + `enhance_lowlight()` before classic variants (7 total: +gamma, +bilateral-Otsu), `normalize_plate/confusion_fix/validate_plate` pure helpers, `read_plate_with_conf() → (text,conf,status)`; `read_plate()` kept compat. `evaluation/ocr_eval.py` scores exact/CER/fixed-by-confusion for viva before/after table.
- Night (D23): new `utils/night.py` (brightness gate V<60, CLAHE-LAB + gamma + bilateral, `dehaze_lite`); `detect.py --night auto|on|off --dehaze --night_thresh` + night count in summary; `training/augment_night.py` cv2 synth (night/rain/fog); `evaluation/day_night_eval.py` day-vs-night yield/OCR table.
- Live (D24): new `backend/live.py` hub (queues + 20-msg history); `POST /api/live/publish/{camera_id}` + `GET /api/live/status/{camera_id}`; WS replays history then streams + ping (was stub). Frontend `connectLiveWS()` + `ws: live/polling` badge, 8 s poll now fallback-only; ingest/verify/challan publish events.
- Polish (D25): `backend/pdfutil.py` multi-line challan PDF (fields + QR placeholder, no reportlab) replaces 1-liner; `backend/notify.py` console + Telegram fail-open hooked to verify/challan/watchlist; `GET /api/violations?fuzzy&max_dist` Levenshtein OCR-tolerant search + frontend fuzzy toggle + shared `validate_plate` in `_plate_status`.
- P2 lite (D26): `backend/models.py` + `Watchlist`/`CitizenReport`; new `backend/routers/p2.py` — citizen open upload (`output/citizen/` + watchlist auto-check), watchlist CRUD/check + ingest-time hit notify, `/reid/trail`, `/summary/timeline`, `/i18n?lang=en|hi|gu`, `/research/agreement` (D15 metric). Frontend Citizen + Watchlist pages.
- Docs: `decisions.md` D22–D26; `flow.md` big-picture/steps/modules/limitations updated.
- Tests: `tests/test_ocr_night_p2.py` (8 pure tests, no torch/easyocr); backend `py_compile` clean expected; JS not executed (no node — verify via uvicorn + browser).

## 2026-09-11 — Explicit transfer learning in train_indian_model.py
- `--pretrained yolov8n.pt` (default, auto-download) passed explicitly to `model.train()` — no more relying on trainer defaults; `--pretrained none` for pure scratch. `--freeze N` added (default 0, try 10).
- Run: `cd training && python train_indian_model.py --data ../datasets/indian_traffic/data.yaml --epochs 80 --batch 16 --name indian_model` and confirm `Transferred X/Y items` with X>0.

## 2026-09-11 — Migrate to single Indian-traffic model (nc=6), drop face pipeline
- Dataset: `dataset-2/` → `datasets/indian_traffic/` (6390 train / 268 valid / 266 test); `data.yaml` paths `./train/images`, typos fixed (`tripple riding`→`triple riding`, `withouthelmet`→`without helmet`); verified triple boxes are whole-bike (IoU~0.8 vs bike).
- `detection/model_inference.py`: single `Models(model_path, conf_helmet/nohelmet/triple/mobile/plate)` with typo-tolerant `_norm()`; `detect_bikes/nohelmets/triples/mobiles/plates`; legacy dual kwargs warn-ignored.
- `detection/violation_logic.py`: presence rules (bare box / triple+IoU≥0.20 / mobile box) + `nohelmet/triple/mobile_count` fields; `tests/test_violation_logic.py` rewritten (9 tests).
- `detection/motorcycle_pipeline.py`: face branch + rider fallback deleted; draws bare/triple/mobile boxes; `**legacy` tolerant.
- Entry points: `detect.py` / `test_image.py` / `debug_test.py` / `check_models.py` single `--model`; `commands.txt` rewritten.
- Training: `arch/enhanced_indian.yaml` (nc=6) + `train_indian_model.py`; `evaluate_models.py` single `--model --data`; eval scripts single-model (+`mobile_use` CM column, template updated).
- Backend: `Mobile Use` fine ₹1500; dashboard search select + 5th KPI.
- Docs: `flow.md` rewritten, D20–D21 added.
- Old helmet/face weights, YAMLs, Vietnamese datasets left on disk untouched (dead, not referenced).

## 2026-09-11 — Fix backend startup: drop passlib, silence pydantic warning
- `backend/auth.py`: bcrypt used directly (`hashpw/gensalt/checkpw`) instead of passlib — passlib is unmaintained and crashes against bcrypt>=4 (`__about__` AttributeError + 72-byte ValueError on seed). `backend/requirements.txt`: `passlib[bcrypt]` → `bcrypt`.
- `backend/schemas.py`: `ConfigDict(protected_namespaces=())` on `ViolationIn` — kills the `model_version` startup warning.
- If you already installed backend deps: `pip install -r backend/requirements.txt` again (or `pip uninstall -y passlib`), delete the half-made `violations.db`, restart `uvicorn`.

## 2026-09-11 — Dashboard (ROADMAP 4): modern dark SPA, mobile-ready
- New `frontend/` (`index.html`, `styles.css`, `app.js`): 5 pages (Live, Violations, Search, Challans, Analytics), JWT login gate, KPI strip, violation cards + detail modal (verify / false-positive / OCR correction / issue challan), challan list (paid/contested, PDF), Chart.js analytics (type/status/hour), camera list + add form.
- Microinteractions: toasts, skeleton shimmer, hover lifts, button press states, modal transitions, new-violation toast on poll, copy-plate, `/` focuses search, `R` refreshes, `Esc` closes, live pause toggle, bottom nav + safe-area on mobile, reduced-motion support.
- Backend: `GET /api/challans` + `PATCH /api/challans/{cid}?status=` added; `GET /api/analytics/summary` (type/hour/camera/status, cached 60s); static mount (`/dashboard/`, `/static`); analytics cache invalidated on ingest/verify.
- Tests: backend `py_compile` OK; ML tests 13/13 + 7/7; JS not executed here (no node in sandbox — verify with `uvicorn` + browser).

## 2026-09-11 — Native Postgres + Redis (no Docker) + search cache
- Re-added `psycopg[binary]` + `redis` to `backend/requirements.txt` for NATIVE host services (still no Docker); SQLite remains default until `DATABASE_URL`/`REDIS_URL` set.
- New `backend/cache.py`: fail-open Redis helper (`enabled/get_json/set_json/invalidate_prefix`, 30s TTL); `GET /api/violations` cached + invalidated on ingest/verify; `/health` reports `{db: sqlite|postgres, redis: on|off}`.
- `backend/config.py` + `.env.example`: native Postgres/Redis URLs documented as commented opt-ins.
- Tests: `py_compile` OK; ML tests 13/13 + 7/7; backend test skips without deps.

## 2026-09-11 — 3.2 backend without Docker + living docs + detect.py DB switch
- Removed Docker: deleted `docker-compose.yml`, `Dockerfile.api`; dropped `psycopg/redis/boto3` from `backend/requirements.txt`; `backend/config.py` + `storage.py` local-only (SQLite + `./output/backend_evidence`); `.env.example` simplified.
- `detect.py`: `--use_db --camera_id --model_version` flags; lazy logger import (CSV default, `DBLogger` with `--use_db`); save passes `valid_helmet_count/unhelmeted_count`.
- Docs: `flow.md` rewritten to full project (pipeline + backend, no Docker); created `decisions.md` (D01–D15); created this `changelog.md`.
- Tests: `py_compile` OK; `test_violation_logic` 13/13, `test_box_utils` 7/7; `test_backend_32` skips cleanly without backend deps.

## 2026-09-11 — Backend 3.2 skeleton (FastAPI + SQLite + JWT + challans)
- Added `backend/` (`main`, `models`, `schemas`, `auth`, `routers/violations`, `routers/ops`, `storage`, `dblogger`, `requirements.txt`); track-aware schema (`track_id`, `model_version`, `plate_status`, `status`); endpoints per ROADMAP 3.2 (ingest, search `?plate&type&camera&since&until`, verify with OCR correction, challans verified-only + minimal PDF, cameras, auth, `WS /ws/live/{camera_id}`); seed `admin/admin123`; `tests/test_backend_32.py`.

## 2026-09-11 — Helmet filter relax + OCR gate + valid-count logging
- `_is_rider_region`: top 65%→75%, width 25%→35% (close-up helmets were rejected → false No-Helmet).
- `ocr_utils.read_plate`: reject `<4 chars` or `<2 alnum` (kills `LEA/FBJ` hallucinations).
- `utils/logger`: CSV adds `valid_helmet_count/unhelmeted_count` (posix paths); console shows `Helmets=X(valid=Y)`; old CSVs append compatibly. `detect.py`/`test_image.py` pass valid counts; `test_image` prints valid/total=`valid+unhelmeted`.

## 2026-09-11 — Rider-fallback flood guard + headless + logger detail
- `process_motorcycle(..., annotated_frame, min_moto_h=150, min_moto_w=80)`: detection/OCR on clean frame, draw on canvas; `rider_in_crop` only when bike large enough (distant bikes no longer auto-violate). `detect.py` flags plumbed.
- `detect.py`/`test_image.py`/`debug_test.py`/`check_models.py`: headless-safe `destroyAllWindows`/imshow, argparse paths, missing-weights hints; `detect.py` VideoWriter + fps div-zero guards.
- `flow.md` synced (5% top rule, aspect 2.5, triple=`valid+unhelmeted`).

## 2026-09-11 — Triple-count + OCR upscale + eval fixes
- `violation_logic`: `total = valid + unhelmeted` (was `valid + faces`, double-counted 1 rider as 2).
- `ocr_utils`: single bounded upscale (cap 800x400) instead of 10x blow-up.
- `confusion_matrix_violations`: `labels=[0,1]` (no more 1x1 crash); `test.py` CPU-safe; `model_inference` missing-weights error; `data.yaml` `./train/images` paths; `.gitignore` best-weights exception note.

## 2026-09-11 — requirements.txt + face data restore
- `requirements.txt` recreated (minimal float: ultralytics/torch/opencv/easyocr/numpy/...); `datasets/face_detection/` restored (`nc=1 face`, 1674 train); face `best.pt` placed at `training/runs/detect/face_model_enhanced/weights/best.pt`.
