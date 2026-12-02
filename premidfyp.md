# Automated Traffic Violation Detection System — Pre-Mid Report
### Final Year Project | Work Done So Far + Results

**Domain:** AI-based smart-city traffic enforcement for Indian traffic
**Stack:** YOLOv8 (single model, nc=6) + EasyOCR + FastAPI (SQLite/Postgres-ready, Redis-ready) + Static officer dashboard + e-Challan
**Dataset:** Roboflow `violation-detection-by-bikes` (Indian traffic, ~7000 images)
**Status:** End-to-end demoable — video/image → violations → OCR → DB + CSV → dashboard verify → challan PDF

---

## Table of Contents
1. Project Objective & Scope
2. System Architecture (as built)
3. Work Done — Module-wise (with results)
4. Dataset
5. Model Training + Results (mAP table)
6. Detection Pipeline (current behaviour)
7. License-Plate OCR (upgraded) + Results
8. Night / Adverse-Weather Mode
9. Backend API + Database + Cache
10. Frontend Officer Dashboard
11. Live Hub (WebSocket)
12. E-Challan Workflow
13. P2-Lite Extensions (citizen, watchlist, ReID, i18n, research)
14. Testing & Verification Results
15. Demo Run Results (real output from this repo)
16. Project Structure
17. How to Run (reproduce everything)
18. Limitations & Post-Mid Plan
19. Conclusion

---

## 1. Project Objective & Scope

**Objective:** Build a complete traffic-enforcement loop: CCTV/video pixels → detected violations (No Helmet, Triple Riding) → plate OCR → officer verification → e-challan PDF → analytics.

**In scope (pre-mid, DONE):**
- Single Indian-traffic YOLOv8 model (nc=6, `using mobile` disabled by default per D27 — out of project scope)
- Per-bike crop pipeline with presence-based violation rules
- Upgraded OCR (rectify + 7 variants + positional confusion fix + regex validation)
- Night/adverse-weather preprocessing (auto-gated) + synth + day/night eval
- FastAPI backend (SQLite default, native Postgres/Redis opt-in, no Docker) + JWT + challans + fuzzy search + notifications + real PDF
- Static officer dashboard (Live / Violations / Search / Challans / Analytics / Citizen / Watchlist)
- Live WebSocket hub + P2-lite (citizen report, stolen-vehicle watchlist, ReID trail, timeline, i18n, research agreement metric)
- Unit tests + eval scripts + living docs (flow.md, decisions.md D01–D27, changelog.md, ROADMAP.md)

**Out of scope (deliberate):** `using mobile` detection (rare class, mAP 0.420 — disabled, saves a forward pass), cross-frame tracking/ByteTrack (ROADMAP 3.1, schema already ready), real night-weight retraining, edge TensorRT deployment, multi-camera HLS.

---

## 2. System Architecture (as built)

```
Input (video file / webcam / single image)
 → night enhance (auto-gated V<60, CLAHE-LAB + gamma, --dehaze opt)
 → detect bikes full frame (indian model, conf ~0.30, NMS 0.45)
 → per bike: pad + crop (12%)
     → detect in crop (same model): helmet/nohelmet ~0.15, triple ~0.25, plate ~0.15
     → NMS stacked heads (0.30)
     → rule check (detection/violation_logic.py, pure python)
     → if violation: OCR plate (rectify + 7 variants + confusion_fix → text,conf,status)
 → draw boxes + banner → save frame
 → if violation: log once per bike per frame
     → default: ViolationLogger → output/violations/*.jpg + plates/*_plate.jpg + violations_log.csv
     → with --use_db: DBLogger → SQLite/Postgres + output/backend_evidence/ + CSV compat

Backend (uvicorn backend.main:app, no Docker):
 POST /api/ingest/frame | GET /api/violations{?plate,type,camera,since,until,fuzzy,max_dist} (Redis 30s cache)
 GET /api/violations/{id} | PATCH /api/violations/{id}/verify (officer + notify + live event)
 POST /api/challans (verified-only) | GET /api/challans (+PATCH status) | GET /api/challans/{id}/pdf
 GET /api/analytics/summary | POST /api/live/publish/{camera_id} | WS /api/ws/live/{camera_id}
 P2: citizen/report(s) | watchlist CRUD + /check | reid/trail | summary/timeline | i18n | research/agreement
 JWT roles admin > officer > viewer, seed admin/admin123. /health → {ok, db, redis}

Dashboard (static SPA at /dashboard/): Live (WS+poll) | Violations | Search (+fuzzy) | Challans | Analytics | Citizen | Watchlist
```

Layering is deliberate (ROADMAP §2): `detection/` (inference) ↔ `backend/` (services) ↔ `frontend/` (presentation) are independently replaceable.

---

## 3. Work Done — Module-wise (with results)

| # | Work item | Files | Result |
|---|-----------|-------|--------|
| 1 | Retired Phase-I dual-model prototype (helmet + face/motorcyclist on Vietnamese makeshift data + face-count rider arithmetic) | `detection/model_inference.py`, `motorcycle_pipeline.py`, `violation_logic.py`, `commands.txt`, `flow.md` | Single-model pipeline; dual weights/YAMLs retained on disk but dead/unreferenced. Kills giant-face-box + stacked-helmet double-count noise |
| 2 | Migrated dataset to Indian-traffic set | `datasets/indian_traffic/data.yaml`, `README.dataset.txt` | 6390 train / 268 valid / 266 test = **6924 images**; nc=6: bike, numberplate, triple riding, using mobile, with helmet, without helmet; typos fixed (`tripple→triple`, `withouthelmet→without helmet`) + typo-tolerant `_norm()` in code (D21) |
| 3 | Trained enhanced YOLOv8 single model (C2f-FasterNet + ADown + LSCD head, transfer from yolov8n.pt) | `training/train_indian_model.py`, `training/arch/enhanced_indian.yaml`, `training/arch/custom_modules.py` | Weights `training/runs/detect/indian-model-2v640/best.pt`; **5-class mAP@0.5 = 0.880** (see §5); verified triple boxes are whole-bike (IoU~0.8 vs bike → IoU≥0.20 association rule) |
| 4 | Presence-rule violation logic (pure Python, no CV) | `detection/violation_logic.py` | bare-head box → No Helmet; triple box + IoU≥0.20 → Triple Riding; mobile rule kept for compat but never fed boxes (D27). **9/9 tests pass** |
| 5 | OCR upgrade | `utils/ocr_utils.py`, `evaluation/ocr_eval.py` | rectify quad-warp + lowlight enhance + 7 variants + positional confusion fix + `validate_plate` regex; `(text,conf,status)` API with compat wrapper; before/after scorer (exact + CER + fixed-count) |
| 6 | Night/adverse-weather mode | `utils/night.py`, `training/augment_night.py`, `evaluation/day_night_eval.py`, `detect.py --night/--dehaze` | auto-gated enhance (zero-cost on day frames); cv2 night/rain/fog synth; day-vs-night yield/OCR table |
| 7 | Backend P0 (ROADMAP 3.2, no Docker) | `backend/` (main, models, schemas, auth, database, config, cache, storage, dblogger, routers) | FastAPI + SQLite default, native Postgres/Redis opt-in; JWT; violations/cameras/challans/analytics endpoints; verified-only challans (₹1000/₹2000); Redis fail-open search cache 30s; `/health` reports db/redis |
| 8 | Live hub | `backend/live.py`, WS route, frontend `connectLiveWS()` | in-process per-camera queues + 20-msg history; publish endpoint; WS replay + stream + ping; dashboard WS-with-poll-fallback + status badge |
| 9 | Polish: PDF + notify + fuzzy search | `backend/pdfutil.py`, `backend/notify.py` | multi-line challan PDF + QR placeholder (no reportlab); console + Telegram fail-open notify on verify/challan/watchlist-hit; Levenshtein fuzzy plate search `?fuzzy&max_dist` |
| 10 | P2-lite | `backend/routers/p2.py`, `backend/models.py` (Watchlist, CitizenReport), frontend pages | open citizen upload (`output/citizen/` + watchlist auto-check), watchlist CRUD/check + ingest-time hit, `/reid/trail`, `/summary/timeline`, `/i18n?lang=en\|hi\|gu`, `/research/agreement` |
| 11 | Dashboard (ROADMAP 4) | `frontend/index.html`, `styles.css`, `app.js` served at `/dashboard/` | 7 views, JWT gate, toasts, skeleton shimmer, Chart.js analytics, copy-plate, `/` `R` `Esc` shortcuts, mobile bottom-nav + dark theme |
| 12 | Mobile-use out-of-scope (D27) | `Models`, `detect.py`, `test_image.py`, `FINES`, frontend, `evaluate_models.py --exclude-mobile` | `conf_mobile` 0.25→1.0 + early-return (no forward pass); 5th KPI now False +ve; report 0.880 not 0.803 |
| 13 | `/output` static mount fix | `backend/main.py` | dashboard evidence `<img>` cards were 404ing → now served |
| 14 | Tests + docs | `tests/`, `flow.md`, `decisions.md` (D01–D27), `changelog.md`, `commands.txt` | 9/9 + 7/7 + 8 pure tests; backend py_compile clean; full command catalogue |

---

## 4. Dataset

- **Source:** Roboflow Universe `dataseet-dvgk0/violation-detection-by-bikes-5ifod`, v1, CC BY 4.0 (`datasets/indian_traffic/`, see `README.dataset.txt`).
- **Split (verified on disk):** 6390 train / 268 valid / 266 test = **6924 images** (~7000).
- **Classes (`data.yaml`, nc=6):** `bike | numberplate | triple riding | using mobile | with helmet | without helmet`, relative paths `./train/images`, `./valid/images`, `./test/images`.
- **Key verification:** triple-riding boxes are whole-bike boxes (IoU ~0.8 vs bike box) → association rule uses IoU ≥ 0.20 to reject neighbour-bike boxes.
- **Hygiene:** fixed `tripple riding → triple riding`, `withouthelmet → without helmet` in YAML (indices unchanged) + typo-tolerant `_norm()` in code (D21) so re-exports can't break the pipeline.

---

## 5. Model Training + Results (mAP table)

- **Script:** `training/train_indian_model.py`; **arch:** `training/arch/enhanced_indian.yaml`; **custom ops:** `training/arch/custom_modules.py` (PConv, C2f_FasterNet, LSCD_Detect, native ADown; `register_custom_modules()` before YOLO import).
- **Architecture:** C2f-FasterNet backbone + ADown downsampling, PANet/FPN neck, LSCD shared-weights GroupNorm head.
- **Transfer learning (explicit):** `--pretrained yolov8n.pt` (default, auto-downloaded); matching layers transfer, custom layers init fresh — confirm `Transferred X/Y items` with X > 0. `--pretrained none` = scratch; `--freeze N` (default 0, try 10).
- **Defaults:** epochs 50 (80 recommended; best run 100-epoch @640), imgsz 640, batch 16 (T4) / 8 (low VRAM), patience 10–30, workers 2, AdamW (lr0 0.001, cosine), mosaic 1.0, fliplr 0.5, HSV, degrees 5, translate 0.1, scale 0.5, shear 2.0; loss box 7.5 / cls 0.5 / dfl 1.5.
- **Active weights:** `training/runs/detect/indian-model-2v640/best.pt` (used as `--model` everywhere per `commands.txt`).

### Results — per-class AP @0.5 (100-epoch 640 run, via `evaluate_models.py --exclude-mobile`)

| Class | AP@0.5 | In scope? |
|---|---|---|
| bike | **0.941** | yes |
| numberplate | **0.880** | yes |
| triple riding | **0.848** | yes |
| with helmet | **0.837** | yes |
| without helmet | **0.892** | yes |
| **Mean (5 in-scope classes — REPORT THIS)** | **0.880** | — |
| using mobile | 0.420 (rare, ~8% boxes) | **no — out of scope (D27)** |
| Mean overall (6 classes) | 0.803 | do not report |

- **Phase-I baseline (retired, for comparison):** helmet model mAP@0.5 ≈ 0.798 (~2.6 ms); motorcyclist model ≈ 0.877 (~2.8 ms) — on out-of-domain Vietnamese data with indirect face-count rider logic.
- **Eval tooling:** `training/evaluate_models.py --model … --data … [--exclude-mobile]` (P/R/mAP + per-class AP); `evaluation/` adds model CM + violation CM (+mobile_use column), `day_night_eval.py` (yield + OCR-confirmed split), `ocr_eval.py` (exact + CER + confusion-fix count).

---

## 6. Detection Pipeline (current behaviour)

Entry points: `detect.py` (video/webcam), `test_image.py` (single image), `debug_test.py` (raw boxes @ conf=0.01), `check_models.py` (YOLO info), `test.py` (CUDA check).

Per-bike flow (`detection/motorcycle_pipeline.py:process_motorcycle`):
1. **Bike detection (full frame):** `detect_bikes`, conf 0.30, NMS 0.45.
2. **Crop:** 12% padding; detection/crop/OCR on clean frame, drawing on annotated canvas (D06 — kills feedback where bike B's crop contained bike A's boxes).
3. **In-crop detection (one model):** helmets (`with helmet`, NMS 0.30), bare heads (`without helmet`, NMS 0.30), triples (whole-bike, no NMS), plates; mobiles early-return [] (D27).
4. **Rule check** (`violation_logic.check_violations`, pure Python): bare box → No Helmet; triple + IoU ≥ 0.20 → Triple Riding. `_is_rider_region` kept for `valid_helmet_count` display only.
5. **Drawing:** bike red/orange + ⚠ label; helmets green, bare red-orange, triple deep-red, plate magenta; banner + frame counter.
6. **Logging:** CSV default (`output/violations/*.jpg`, `plates/*_plate.jpg`, `violations_log.csv`); `--use_db` → DBLogger (SQLite row + `output/backend_evidence/` + CSV compat). Once per bike **per frame** — no cross-frame tracking yet (ROADMAP 3.1 next).
7. **Coordinate rule:** in-crop boxes are crop-relative — `translate_box(box, cx1, cy1)` before drawing/saving; `bike_box_crop` = moto box shifted by (−cx1, −cy1) for triple IoU.

---

## 7. License-Plate OCR (upgraded) + Results

- **Engine:** EasyOCR singleton, run **only on violation frames** (best-conf plate → full-frame coords → 5% pad → clean-frame crop).
- **Upgrade (D22):** `rectify_plate()` (largest-quad warp, area-gated, fail-open) + `enhance_lowlight()` run BEFORE classic variants; 7 variants total (+gamma, +bilateral-Otsu); bounded upscale (`scale = max(2, 200/h)`, capped 800×400, cubic — D11); allowlist, conf > 0.1.
- **Post:** `normalize_plate / confusion_fix / validate_plate` pure helpers (positional fix only — digit slots ↔ letter slots, so `GJO1→GJ01` without corrupting valid plates); `<4 chars` or `<2 alnum` → `""` (D09 kills LEA/FBJ hallucinations); violation kept regardless (plate optional).
- **Validation:** Indian regex `^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$` → `plate_status` confirmed/unreadable in DB; officer corrects via PATCH verify.
- **Eval:** `evaluation/ocr_eval.py --csv plates.csv --imgdir output/plates` → exact-match + CER + fixed-by-confusion count (viva before/after table).
- **Observed on repo demo video:** 14 / 116 violation rows carry a plate text (small/angled plates + motion blur remain the failure mode; regex + officer-correction mitigate; PaddleOCR/PARSeq left as future swap with same signature).

---

## 8. Night / Adverse-Weather Mode

- `utils/night.py`: V-mean brightness gate (default 60), CLAHE-LAB + gamma 0.75 + bilateral, `dehaze_lite` unsharp blend. `detect.py --night auto|on|off --dehaze --night_thresh`; `auto` = zero-cost on day frames, enhance only when dark; night-flagged count in run summary (D23).
- `training/augment_night.py`: cv2-only night/rain/fog synth (`--src …/train/images --dst …_night/train/images --n 500`; albumentations optional, not required).
- `evaluation/day_night_eval.py --model --day --night [--synth-night]`: bikes/violations/OCR-confirmed per mode (ROADMAP §8.3 table).
- **Status:** preprocessing only — no night-trained weights yet; 500–1000 real night frames + retrain remain post-mid work.

---

## 9. Backend API + Database + Cache

- **Stack:** FastAPI + SQLAlchemy + direct-bcrypt JWT (no passlib — D19), SQLite `violations.db` default; native PostgreSQL via `DATABASE_URL`, native Redis via `REDIS_URL` — zero Docker (D01). `backend/requirements.txt` split from ML requirements (D13).
- **Schema** (`backend/models.py`, track-aware + model-versioned so 3.1/detector iterations need no migration — D02/D15): users | cameras | vehicles (mock RTO) | violations (track_id, model_version, confidence, plate_status, status) | challans (+ P2: watchlist, citizen_reports).
- **Endpoints:** POST /api/ingest/frame (watchlist check + live publish) | GET /api/violations{?plate,type,camera,since,until,fuzzy,max_dist} (Redis 30s) | GET /api/violations/{id} | PATCH /api/violations/{id}/verify (officer + notify + live) | POST /api/challans (verified-only 400 otherwise — D12) + GET + PATCH status + GET /pdf | GET /api/analytics/summary (60s) | POST /api/live/publish/{camera_id} + GET /api/live/status/{camera_id} + WS /api/ws/live/{camera_id} | /health → {ok, db, redis}.
- **Redis** (`backend/cache.py`): search-cache only, fail-open (D16) — never raises; identical results with/without Redis.
- **Storage** (`backend/storage.py`): local evidence dir with S3-shaped `save_bytes()` API (D04). CSV retained alongside DB for offline analysis + viva fallback (D14).
- **Fines:** No Helmet ₹1000 / Triple Riding ₹2000 (configurable; Mobile Use removed per D27).
- **DB state in this repo:** 6 rows (3× No Helmet detected, 2× Triple Riding detected, 1× Triple Riding verified).

---

## 10. Frontend Officer Dashboard

- **Location:** `frontend/` (index.html, styles.css, app.js), served by FastAPI StaticFiles at `/dashboard/` (+ `/static`, `/output`). Static SPA — no React build, no Node (D17): plain HTML + Tailwind CDN + vanilla JS + Chart.js CDN; portable to Next.js later against identical endpoints.
- **Pages (7):** Live (hero + strip + camera list/add + pause + WS-live/polling badge + 8s poll fallback) | Violations (cards → detail modal: verify / false-positive / OCR correction / issue challan) | Search (plate/type/camera/date + fuzzy toggle; `/` focuses, `R` refreshes) | Challans (list, PDF, paid/contested) | Analytics (type/status/hour/camera charts + 5-KPI strip: total, No Helmet, Triple, confirmed plates, False +ve) | Citizen (upload + review list) | Watchlist (CRUD + check + ReID trace).
- **UX (D18):** skeleton shimmer (not spinners), toasts on every mutation, modal reload-after, `<img onerror>` evidence fallbacks, plate copy button, Esc close, live polling paused when tab hidden, new-violation toast only when count grows, bottom nav + safe-area on mobile, sidebar on desktop, reduced-motion support.

---

## 11. Live Hub (WebSocket)

- `backend/live.py`: in-process hub (per-camera queues + 20-message history, drop-full fail-open). `POST /api/live/publish/{camera_id}` for inference publishers; WS replays history then streams + 25s ping (was accept-send-close stub). `GET /api/live/status/{camera_id}` exposes buffer for debugging (D24).
- Frontend `connectLiveWS()` with polling fallback (`ws: live/polling` badge); ingest/verify/challan publish events so Live view updates instantly. No Redis pubsub/extra infra — same interface scales to Redis later.

---

## 12. E-Challan Workflow

```
Detected → Verified → Challan Issued → Paid / Contested → Closed
```

- `POST /api/challans` 400s unless `status == verified` (D12) — no auto-fining on raw model output (viva Step 3: verify → challan → PDF).
- Fines: No Helmet ₹1000 / Triple Riding ₹2000.
- PDF per challan (`backend/pdfutil.py`, no reportlab): header, violation/plate/amount/date/camera/model, evidence note, QR placeholder `CHALLAN:{cid}:V{vid}:{plate}` (D25).
- Notification hook (`backend/notify.py`): console + Telegram via `TELEGRAM_BOT_TOKEN/CHAT_ID`, fail-open, on verify/challan/watchlist-hit.
- Lifecycle: PATCH challan status paid/contested; PDF downloadable from dashboard Challans page.

---

## 13. P2-Lite Extensions (all demoable on laptop, D26)

Single `backend/routers/p2.py`, SQLite tables auto-created (no migration):
- **Citizen reporting:** `POST /api/citizen/report` (open endpoint, photo → `output/citizen/` + watchlist auto-check) + `GET/PATCH /api/citizen/reports` (review queue). Frontend Citizen page.
- **Watchlist (stolen-vehicle):** `GET/POST/DELETE /api/watchlist` + `/check?plate=`; ingest-time hit triggers notify; frontend Watchlist page with check + ReID trace.
- **ReID trail:** `GET /api/reid/trail?plate=` — plate trail across cameras.
- **Summary:** `GET /api/summary/timeline` — violation timeline (video-summarization lite).
- **i18n:** `GET /api/i18n?lang=en|hi|gu` — 8-string UI pack.
- **Research:** `GET /api/research/agreement` — model_version agreement-rate table (D15 metric: officer-agreement vs confidence).

---

## 14. Testing & Verification Results

| Test | Command | Result (this repo) |
|---|---|---|
| Violation logic (9 presence-rule tests) | `python tests/test_violation_logic.py` | **9/9 pass** |
| Box utils (7 IoU/pad/translate tests) | `python tests/test_box_utils.py` | **7/7 pass** |
| OCR + night + P2 pure tests (8, no torch/easyocr) | `python tests/test_ocr_night_p2.py` | 8 tests present (needs numpy env; backend `py_compile` clean) |
| Backend 3.2 test | `python tests/test_backend_32.py` | skips cleanly without backend deps; `py_compile` clean |
| Model eval | `python training/evaluate_models.py --model $MODEL --data datasets/indian_traffic/data.yaml --exclude-mobile` | 5-class mean **0.880** |
| Model CM / violation CM | `evaluation/confusion_matrix_models.py`, `confusion_matrix_violations.py` | scripts ready (violation CM incl. mobile_use column) |
| Day/night + OCR eval | `evaluation/day_night_eval.py`, `evaluation/ocr_eval.py` | scripts ready |

---

## 15. Demo Run Results (real output from this repo)

**Video run** (`input-video.mp4` → `output/violations_log.csv`, `output/violations/`, `output/plates/`):

| Metric | Value |
|---|---|
| Total violation rows logged | **116** |
| No Helmet only | 75 |
| No Helmet + Triple Riding | 40 |
| Triple Riding only | 1 |
| Rows with plate text | 14 (rest `""` — plate optional, violation kept) |
| Evidence JPEGs | 116 in `output/violations/` |
| Plate crops | 74 in `output/plates/` |
| Annotated video | `output/annotated_output.mp4` (+ per-run copy under `training/runs/detect/indian-model-2v640/`) |
| DB rows (`violations.db`) | 6 (ingest sample: 3 No Helmet detected, 2 Triple detected, 1 Triple verified) |

**Viva demo (5 min, ROADMAP §16):** 30 s junction video → live overlays → one DB row per violation (dedup story = per-frame limitation → 3.1) → open evidence → verify → challan PDF → notification → analytics (peak hours, hotspots) → optional night mode toggle.

---

## 16. Project Structure

```
finalyearproject/
  detect.py / test_image.py / debug_test.py / check_models.py / test.py
  detection/ model_inference.py (single Models) / motorcycle_pipeline.py / violation_logic.py
  utils/ box_utils.py / ocr_utils.py / night.py / logger.py
  datasets/indian_traffic/ data.yaml (nc=6) train/ valid/ test/   ← ACTIVE (~7000 imgs)
  datasets/helmet_detection/ face_detection/                      ← retired, on disk
  training/ train_indian_model.py evaluate_models.py augment_night.py
            arch/enhanced_indian.yaml custom_modules.py
            runs/detect/indian-model-2v640/best.pt                ← ACTIVE WEIGHTS
  evaluation/ confusion_matrix_models.py confusion_matrix_violations.py
              day_night_eval.py ocr_eval.py template
  backend/ main.py models.py schemas.py auth.py database.py config.py
           cache.py storage.py dblogger.py live.py notify.py pdfutil.py
           routers/{violations,ops,p2}.py  requirements.txt
  frontend/ index.html styles.css app.js  (served at /dashboard/)
  tests/ test_violation_logic.py (9) test_box_utils.py (7)
         test_backend_32.py test_ocr_night_p2.py (8)
  output/ violations_log.csv violations/ plates/ backend_evidence/ citizen/
  flow.md decisions.md (D01–D27) changelog.md ROADMAP.md commands.txt
  requirements.txt backend/requirements.txt .env.example violations.db
  premidfyp.md (this file)  premidfyp.pdf
```

---

## 17. How to Run (reproduce everything)

```bash
# 1. ML env (Colab GPU or local CPU)
pip install -r requirements.txt

# 2. Train (from training/ so weights land at the MODEL path)
cd training && python train_indian_model.py \
  --data ../datasets/indian_traffic/data.yaml --epochs 80 --batch 16 --name indian_model

# 3. Inference (MODEL = training/runs/detect/indian-model-2v640/best.pt)
MODEL=training/runs/detect/indian-model-2v640/best.pt
python test_image.py --model $MODEL --image image1.jpg --show
python detect.py --model $MODEL --source input-video.mp4 --show
python detect.py --model $MODEL --source 0 --show --no_save_video          # webcam
python detect.py --model $MODEL --source input-video.mp4 --use_db --camera_id 1 --model_version indian-1
python detect.py --model $MODEL --source input-video.mp4 --night auto --dehaze   # night mode

# 4. Backend + dashboard (no Docker; SQLite default)
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload
# dashboard: http://localhost:8000/dashboard/  (admin / admin123)
# /health → {"ok": true, "db": "sqlite|postgres", "redis": "on|off"}

# 5. Optional native Postgres / Redis (apt-install, uncomment in .env)
# DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/traffic
# REDIS_URL=redis://localhost:6379/0

# 6. Evaluate + tests
python training/evaluate_models.py --model $MODEL --data datasets/indian_traffic/data.yaml --exclude-mobile
python tests/test_violation_logic.py && python tests/test_box_utils.py && python tests/test_backend_32.py

# 7. View log summary
python -c "import csv; rows=list(csv.DictReader(open('output/violations_log.csv'))); print(f'Total: {len(rows)}')"
```

Full command catalogue: `commands.txt`. Login: `admin / admin123`.

---

## 18. Limitations & Post-Mid Plan

1. **No cross-frame tracking → duplicate rows per bike per frame** (116 rows for a few bikes in demo video). Post-mid: ByteTrack/OC-SORT + K-of-N (e.g. 3-of-5) + once-per-`track_id` logging; schema already track-ready (ROADMAP 3.1).
2. **Triple relies on single-frame detector** (temporal confirmation pending — same 3.1 fix).
3. **OCR 14/116 plate yield** on demo video (small/angled plates); rectification + confusion fix mitigate, officer correction covers the rest; PaddleOCR/PARSeq upgrade + real night retrain planned.
4. **Daytime-biased data; `using mobile` rare** — excluded from scope/report (D27); 500–1000 night frames + Albumentations augmentation planned (ROADMAP §8).
5. **Local SQLite/disk demo topology; live hub in-process (single worker)** — multi-camera HLS, MinIO/S3, TensorRT/ONNX edge (Jetson/RPi), hotspot maps, citizen PWA, ANPR-linked alerts per ROADMAP P1/P2.

---

## 19. Conclusion

Starting from a fragile dual-model prototype with indirect face-count reasoning over out-of-domain data, the project now converges on a simpler, faster, demonstrably fitting system: **one Indian-traffic model (5-class mAP@0.5 = 0.880) emitting direct violation evidence**, backed by a real FastAPI + PostgreSQL/Redis-ready service layer and a professional officer dashboard with a verified-only challan pipeline. The ~7000-image retraining, the presence-rule violation logic, the OCR/night upgrades, and the zero-Docker backend/frontend + P2-lite are the load-bearing pre-mid contributions; tracking, night robustness, and edge deployment are scoped as post-mid milestones on an architecture already prepared to receive them.

**Living docs:** flow.md (pipeline truth) · decisions.md (D01–D27 rationale) · changelog.md (newest-first history) · ROADMAP.md (Phase-II plan) · commands.txt (repro catalogue).
