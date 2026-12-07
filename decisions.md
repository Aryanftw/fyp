# Decisions — why each choice was made

> Updated whenever a non-obvious call is made. Rule: if someone could ask "why not X?", answer here.

## D01 — No Docker anywhere
- Context: team runs on Colab + personal PCs, no ops capacity, viva demo on laptop.
- Decision: SQLite + local evidence dir + native Postgres/Redis as opt-ins, `uvicorn` directly. Deleted `docker-compose.yml`, `Dockerfile.api`; dropped `boto3`.
- Consequence: zero infra setup by default; native `apt install postgresql redis-server` + env vars when needed. If multi-machine prod ever needed, same `DATABASE_URL`/`REDIS_URL` interface scales.

## D16 — Redis is search-cache only, fail-open
- Context: Redis re-added natively; must never break SQLite-only runs or Colab.
- Decision: `backend/cache.py` never raises — `enabled()` false when URL empty/down; search caches 30s, ingest/verify invalidate `viol:` prefix.
- Why: dashboard search gets faster with Redis, identical results without it.

## D17 — Dashboard is static SPA, no React build
- Context: ROADMAP says React/Next.js; sandbox has no node, team demos on Colab + laptop, no Docker.
- Decision: `frontend/` = plain HTML + Tailwind CDN + vanilla JS + Chart.js CDN, served by FastAPI StaticFiles at `/dashboard/`. Zero build step, mobile-first CSS, same 5 pages + API contract a React app would use.
- Why: shippable today, professional dark theme achievable without toolchain; can port to Next.js later against identical endpoints.

## D18 — Dashboard UX details
- Skeleton shimmer (not spinners) for grids; toasts for every mutation; modal actions reload-after.
- Evidence `<img onerror>` fallbacks (missing files show "no image", never broken icons).
- Plate copy button (clipboard + toast); keyboard `/` search, `R` refresh, `Esc` close; live polling 8s, paused when tab hidden or toggled; new-violation toast only when count grows.
- Bottom nav + safe-area padding on mobile; sidebar on desktop; reduced-motion media query.

## D02 — Backend before tracking (3.2 before 3.1)
- Context: ROADMAP order is 3.1→3.2, but pipeline already floods CSV with per-frame rows.
- Decision: build 3.2 first with track-aware schema (`track_id` nullable, defaults to `moto_idx`).
- Why: unblocks API/dashboard/challan work now; 3.1 later just fills `track_id` + calls ingest once per track. No migration.

## D03 — SQLite default, Postgres-ready interface
- `DATABASE_URL` env switches engine; `SessionLocal` shared. `violations.db` auto-created + seed admin.
- Why: runs on Colab without services; `DATABASE_URL` + same models scale later.

## D04 — Local evidence storage, S3-shaped API
- `backend/storage.save_bytes(name, data) -> key`. Was S3/MinIO-capable, cut to local-only per D01.
- Why: same call site works if object storage returns; evidence paths stay portable (posix).

## D05 — Triple Riding = valid + unhelmeted (not valid + faces)
- A helmeted face lives in both counts. `valid + faces` counts 1 rider as 2.
- Decision: `total = valid_helmet_count + unhelmeted_count`. Tests encode this.

## D06 — Clean frame vs annotated canvas split
- Detecting on drawn boxes caused feedback (bike B's crop contained bike A's boxes).
- Decision: `process_motorcycle(frame, annotated_frame)` — detection/crop/OCR on clean, draw on canvas.

## D07 — Rider fallback gated by bike size (150x80 default)
- Crop always contains a motorcyclist (it IS a bike crop) → ungated fallback made every distant bike a No-Helmet.
- Decision: trust fallback only when bike box large enough to judge; flags `--min_moto_h/w`.

## D08 — Helmet position filter 75% / 35% (was 65% / 25%)
- Colab video: close-up helmets rejected (low + wide in crop) → false No-Helmet on helmeted riders.
- Decision: relax to top-75%, width ≤35%. Still kills bottom reflectors/tail-lights.

## D09 — OCR length gate (>=4 chars, >=2 alnum)
- EasyOCR hallucinated `LEA/FBJ` on background at plate conf 0.30.
- Decision: return `""` below gate; keep violation (plate optional). Regex `^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$` → `confirmed/unreadable` in DB; officer corrects via PATCH.

## D10 — Face thresholds stay low, filter geometrically
- Face model emits giant boxes (e.g. 0.43 conf covering half frame). Raising conf kills true small faces.
- Decision: keep `conf_face ~0.20-0.35`, kill giants by size/aspect (`>0.40w`, `>0.50h`, aspect>2.5, tiny-noise floor) + 5%-top rule.

## D11 — OCR upscale single bounded factor (cap 800x400)
- Old `w*scale*2` gave 10x blow-ups (h=20 → 10x), slow + worse OCR.
- Decision: `scale = max(2, 200/h)`, capped resize, cubic.

## D12 — Challan requires verified violation
- `POST /api/challans` 400s unless `status==verified`. Fines configurable (1000/2000 defaults).
- Why: prevents auto-fining on raw model output; matches viva Step 3 (verify → challan → PDF).

## D13 — Minimal-float requirements, split ML vs backend
- `requirements.txt` (ML) + `backend/requirements.txt` (API) float unpinned for Colab churn.
- Why: one env breaks the other otherwise (torch vs fastapi pins). Pin only for final report repro.

## D14 — CSV retained alongside DB
- `DBLogger` writes SQLite AND appends compat CSV; `ViolationLogger` keeps working with `--use_db` off.
- Why: offline analysis + viva fallback if API down; old CSVs append (new cols empty for old rows).

## D15 — Models improve by reiteration, backend versions them
- `violations.model_version` (e.g. `helmet-2|face-1`) + `confidence` stored per row.
- Why: retrain without backend changes; officer-agreement-vs-confidence metric later quantifies gains.

## D19 — bcrypt direct, no passlib
- Context: cold start crashed — passlib (unmaintained since 2020) breaks against bcrypt>=4 (`__about__` AttributeError, then 72-byte ValueError during admin seed).
- Decision: `bcrypt.hashpw/gensalt/checkpw` called directly (with `[:72]` truncation guard); `passlib` removed from requirements.
- Pydantic `model_version` startup warning fixed with `ConfigDict(protected_namespaces=())`.

## D20 — Single Indian-traffic model replaces dual pipeline (nc=6)
- Context: old Vietnamese makeshift data (helmet/plate/motorcyclist + separate face set) never fit Indian traffic; new Roboflow set has direct violation classes: bike, numberplate, triple riding (whole-bike box, IoU~0.8 vs bike — verified), using mobile, with/without helmet (6390/268/266).
- Decision: ONE model, presence-based rules (no_helmet box = No Helmet; triple box + IoU≥0.20 vs this bike = Triple Riding; mobile box = Mobile Use ₹1500). Face model, face filters, helmeted-face suppression, `rider_in_crop` fallback, and face-count arithmetic all deleted. `Models()` takes legacy kwargs but ignores them with a warning.
- Consequence: kills the two worst noise sources (giant face boxes, stacked-helmet double counts). Old helmet/face weights + YAMLs + Vietnamese datasets kept on disk but dead; `commands.txt` rewritten around `--model`.

## D21 — Class-name typos handled twice
- Context: Roboflow export spells 'tripple riding' and 'withouthelmet'.
- Decision: fixed strings in `datasets/indian_traffic/data.yaml` (indices unchanged, so labels stay valid) AND `_norm()` in code accepts both spellings — re-exports can't break the pipeline either way. Display layer always shows clean names.

## D22 — OCR upgrade: rectify + 7 variants + positional confusion fix
- Context: ROADMAP §5 demanded rectification/CLAHE/confusion mapping/Paddle upgrade + before/after study. Angled + night plates were the top OCR failure.
- Decision: `rectify_plate()` (largest-quad warp, area-gated, fail-open) + `enhance_lowlight()` run BEFORE the classic 5 variants; added gamma + bilateral-Otsu variants (7 total). `normalize_plate/confusion_fix/validate_plate` pure helpers shared with backend; positional fix only (digit slots ↔ letter slots) so `GJO1→GJ01` without corrupting valid plates. `read_plate()` kept as compat wrapper over `read_plate_with_conf() → (text, conf, status)`.
- Why: no new deps (cv2 only), EasyOCR stays; `evaluation/ocr_eval.py` scores exact-match + CER + fixed-by-confusion count for the viva before/after table. PaddleOCR/PARSeq left as future swap — same function signature.

## D23 — Night/adverse-weather: gated enhance, cv2-only synth
- Context: ROADMAP §8 wanted CLAHE/Zero-DCE/Retinex + 500–1000 night frames + day/night mAP split. No GPU budget for Zero-DCE in pipeline.
- Decision: `utils/night.py` (V-mean brightness gate default 60, CLAHE-LAB + gamma 0.75 + bilateral, `dehaze_lite` unsharp blend). `detect.py --night auto|on|off --dehaze --night_thresh`; auto = zero-cost on day frames, enhance only when dark. `training/augment_night.py` synthesises night/rain/fog with cv2 (albumentations optional, not required); `evaluation/day_night_eval.py` reports bikes/violations/OCR-confirmed per mode for the §8.3 table.
- Why: deterministic, laptop-safe, testable without new weights; real night collection still recommended for retraining.

## D24 — Live socket: in-process hub + WS + publish endpoint
- Context: `WS /ws/live/{camera_id}` was accept-send-close stub; dashboard polled every 8 s. ROADMAP wants live overlays + track IDs.
- Decision: `backend/live.py` hub (per-camera queues + 20-msg history, drop-full fail-open). `POST /api/live/publish/{camera_id}` for inference publishers; WS replays history then streams + 25 s ping. Frontend `connectLiveWS()` with polling fallback (`ws: live/polling` badge); ingest/verify/challan publish events so Live updates instantly.
- Why: no Redis pubsub/extra infra; same interface scales to Redis later. `GET /api/live/status/{camera_id}` exposes buffer for debugging.

## D25 — Polish: real challan PDF + notify + fuzzy search
- Context: PDF was 1-line, no notification, `contains` search missed OCR off-by-one plates.
- Decision: `backend/pdfutil.py` multi-line PDF (header, violation/plate/amount/date/camera/model, QR placeholder `CHALLAN:{cid}:V{vid}:{plate}`, no reportlab). `backend/notify.py` console + Telegram via `TELEGRAM_BOT_TOKEN/CHAT_ID`, fail-open, hooked into verify/challan/watchlist-hit. `GET /api/violations?fuzzy=true&max_dist=2` Levenshtein + substring, in-Python after capped 500-row fetch; cache key includes fuzzy flags.
- Why: demo-grade PDF + notifications today, zero new requirements; fuzzy keeps SQLite (no pg_trgm needed).

## D26 — P2 lite: citizen, watchlist, ReID, summary, i18n, research
- Context: ROADMAP P2 (citizen app, stolen-vehicle, i18n, summarization, ReID, paper) risked scope blowout.
- Decision: single `backend/routers/p2.py`, SQLite tables `watchlist` + `citizen_reports` (auto-created, no migration). Citizen upload open endpoint (photo → `output/citizen/`, watchlist auto-check); watchlist CRUD + `/check` + ingest-time hit notify; `/reid/trail?plate=` plate trail across cameras; `/summary/timeline` violation timeline (video-summarization lite); `/i18n?lang=en|hi|gu` 8-string UI pack; `/research/agreement` model_version agreement-rate table (D15 metric). Frontend Citizen + Watchlist pages, no new build step.
- Why: all P2 demoable on laptop in 5-min viva without Flutter/hardware; full apps (PWA, ANPR-linked alerts) stay future work.

## D27 — 'using mobile' out of scope: disabled by default, weights unchanged
- Context: 100-epoch 640 retrain hit mAP@0.5 0.803 overall but `using mobile` only 0.420 (rare, ~8% boxes) while the 5 in-scope classes average 0.880. Mobile is not in the project scope.
- Decision: keep nc=6 weights as-is (no retrain); `conf_mobile` default 0.25 → 1.0 in `Models`/`detect.py`/`test_image.py`, `detect_mobiles()` early-returns [] (saves a forward pass). Violation-logic mobile rule kept for backward compat (tests pass) but pipeline never feeds it boxes. `FINES` drops Mobile Use; frontend search dropdown + KPI strip drop Mobile (KPI shows False +ve instead). `evaluate_models.py --exclude-mobile` reports the 5-class mean. Report 0.880, not 0.803.
- Why: no GPU re-spend for ~+0.5 pt capacity gain; old Mobile rows (if any) still render via tolerant chips/FINES fallback.

## D28 — Video-recall fix batch (infer 832, single-pass crop, cross-class NMS, pad_box crash)
- Context: val mAP@0.5 0.88 (5-class, 268 clean stills) didn't transfer to video: missed distant bikes (bike 0.30 too high, infer 640, frame_skip 2), empty photos with no fallback, false No-Helmet (same head firing helmet + nohelmet; bottom blobs as heads), loose triple (IoU 0.20 fired on neighbours), 5 forward passes per bike per frame, and `pad_box` had an UnboundLocalError crashing every crop.
- Decision: `Models(imgsz=832, conf 0.20 / crops 0.10 / triple 0.20)` + `model(img, conf, imgsz)` (round, not truncate); `detect_in_crop()` single forward pass per crop (old per-class methods kept for compat); `resolve_helmet_conflict` IoU 0.5 + rider-region gate on bare heads; triple IoU 0.45 + area ≥0.35×bike; empty-frame/photo fallback retry at conf×0.4 (floor 0.05); `frame_skip` 2→1; startup banner prints effective thresholds.
- Why: no retrain, max recall + speed first (single pass ~4-5x faster on crops); retrain at 832 + labeled video frames remains the follow-up if small-object recall still lags.

## D29 — Plate accuracy P0: associate, gate, consensus, one CSV schema
- Context: video plates were garbage (`SH1MP0R1M`, `BERGERS`, `PH01OGR4PHY`) while val mAP looked fine. Diagnosis: plate box chosen by `max(conf)` anywhere in the padded crop (often a logo/neighbour), no plate NMS, `_pick_best` preferred longer text, regex too strict (no BH), length-only gate, silent PARSeq dep failures, and `ViolationLogger`/`DBLogger` wrote 10- vs 11-column rows into the same CSV (shifting `plate_text` to `No Helmet`).
- Decision: (1) `utils/plate_utils.py` pure helpers — format scoring, BH-aware validity, geometry, lower-bike association, sharpness-weighted consensus. (2) OCR picks by validity→format→length→conf and gets a colour `plate_likeness` gate plus `read_plate_checked` geometry/plausibility rejection (EasyOCR fallback when Paddle absent). (3) Pipeline NMS + associates plates to the bike before OCR; rejected crops never log text or save images. (4) Tracker keeps 30 reads and logs consensus (one sharp frame rescues blurry neighbours). (5) Single canonical 17-column `CSV_FIELDS` + `ensure_csv_header()` that backs up incompatible logs to `*.legacy_<ts>`.
- Why: precision-first without a retrain; `--no_plate_gate` is an exact escape hatch to old behaviour, so nothing that worked is lost. Colour thresholds are heuristic and unvalidated in the Linux/WSL shell (no cv2/numpy there) — verify on real clips and tune `plate_likeness` if recall drops.

## D30 — Video-upload speed: skip redundant OCR, batch PARSeq, warm the stack
- Context: a 6 s clip felt minutes-long. Profiling the loop showed OCR was the dominant cost: it ran on every frame for every violating bike, and `_parseq_read_variants` called PARSeq once per preprocessing variant (7 CPU forwards per plate). First request also paid YOLO + Paddle/PARSeq cold init.
- Decision: (1) After a track has a **valid** plate, throttle OCR to once per `ocr_every` source frames (default 10; `0/1` = every frame) — the plate is identical frame-to-frame, so re-OCRing is pure waste. (2) Batch all variants into one PARSeq forward; skip PARSeq when the first engine already returns a valid plate at conf ≥ 0.55. (3) Add `crop_imgsz` so per-bike crop passes can run at 640 while the full-frame pass stays 832 (upload default 640; full-frame merge still protects recall). (4) Background `warmup()` at server startup (`INFER_WARMUP=0` disables) removes first-upload init latency.
- Why: algorithmic wins with no new dependencies and no accuracy recipe change — invalid/unreadable plates still OCR every frame, and `--ocr_every 1`/`crop_imgsz 0` restore the old timing exactly. Remaining cost is YOLO CPU inference at 832; if still too slow, lower `--imgsz`/`--crop_imgsz` or raise `frame_skip` (UI already exposes it).

## D31 — Upload speed round 2: throttle all OCR, skip large-bike crop pass, profiler
- Context: first speed pass (D30) only helped ~20% (245 s → 195 s on a 6 s clip). Cause: the OCR throttle only skipped frames after a **valid** plate appeared; when plates were unreadable, OCR still ran every frame. Per-bike YOLO crop passes on already-large bikes were also redundant with the full-frame 832 pass.
- Decision: (1) Throttle OCR per track **regardless of validity** (`--ocr_every`, default 10) — a never-readable plate now costs one attempt per N frames, not per frame. (2) Skip the per-bike crop YOLO pass when the bike's short side ≥ `crop_skip_frac` (default 0.18) of the frame's short side; rely on the full-frame→crop merge for large bikes, keep crop upscaling for small/distant ones. (3) Cap PARSeq to the 3 best variants (`PARSEQ_MAX_VARIANTS`, default 3) and allow `OCR_DISABLE_PARSEQ=1` fast mode. (4) Add `--profile` printing per-stage seconds and OCR call counts so tuning is measured, not guessed.
- Why: correctness/recall is preserved on small/distant bikes and unreadable plates still get periodic retries; `--ocr_every 1 --crop_skip_frac 0` restores old timing. Profile output tells us whether remaining time is YOLO or OCR.

## D32 — Two-line Indian plates: order-aware line merge + split rescue
- Context: two-row plates (`GJ01` on top, `AB1234` below) were read as only one row. Causes: `_paddle_read` blindly `" ".join(texts)` in detector order; PARSeq is single-line and squashes both rows; a partially-read row is 4–6 chars so it never passes the plate format check.
- Decision: (1) `utils/plate_utils.combine_lines()` (pure) merges OCR lines in every order (perms ≤3 lines) and keeps the most plate-like concatenation. (2) `_paddle_read` uses it instead of blind joining. (3) `read_plate_with_conf` gains a two-line rescue: if the single-line read is invalid and the crop is tall/narrow (`_looks_two_line`, aspect < 2.6), split the crop into overlapping top/bottom halves, OCR each (Paddle first, PARSeq falls back per half), and recombine both orders. (4) Only triggers on invalid reads, so readable single-row plates pay nothing extra.
- Why: fixes the common PARSeq-only/Paddle-partial case without a retrain or new deps; the aspect heuristic keeps single-row plates (wide, ≥2.6:1) on the fast path. If a detector box covers only one row of a two-row plate, vertical crop expansion is the remaining (unimplemented) fallback.

## D33 — OCR speed round 3: recognition-only fast path + bounded fallback + track plate-lock
- Context: after D32 the plates were right but the 468-frame `video-2.mp4` took **592 s** — PaddleOCR's full detect+rec pipeline ran ~1.04 s/call (462 calls). The text-detection stage is redundant on tight plate crops, and the tracker kept re-OCRing bikes whose plate was already known.
- Decision: (1) Primary OCR is `paddleocr.TextRecognition` (recognition-only, ~100–180 ms/line) on colour variants; `_ocr_core(..., line=True)` returns one row immediately so two-line halves stay cheap. (2) The full `paddleocr.PaddleOCR` pipeline is a **bounded** fallback — one variant, only when the rec-only read has <8 alnum (a long-but-invalid read is almost always a different plate/bad state code, not something detection fixes). (3) `read_plate_with_conf` routes tall crops (`_looks_two_line`) directly to split→rec-per-row→`combine_lines` instead of a wasted full-crop read. (4) `BikeTrack.plate_locked()` skips OCR once a track has 3+ reads, a plausible plate and conf ≥ 0.82; `--ocr_every 1` keeps the old every-frame behaviour. (5) Warmup loads the rec model; PARSeq stays opt-in (`OCR_ENABLE_PARSEQ=1`) because it hallucinated plates with constant 0.8 conf and crashed the GPU alongside YOLO.
- Why: rec-only is ~10x cheaper *and* more accurate on tight lines; the bounded fallback caps worst-case cost; plate-lock removes redundant re-reads. Measured on `video-2.mp4`: 592 s → **146.8 s** (3.2 fps), OCR 478.6 → 52.9 s, reads 82 → 42, target `MP04ZR7493` intact. `verify_e2e.py --backend` 15/15. Trade-off: once locked, later sharper frames can't revise the track plate, so the 3-read/0.82 threshold is the tunable precision/latency knob.

## D34 — Clip-level evaluation harness (plates + violations + latency)
- Context: the repo had model-level confusion matrices and a crop-level OCR study, but no way to state end-to-end system quality on a clip ("3/3 plates, CER, P/R/F1, fps"). Without that, accuracy claims were anecdotal.
- Decision: add root `evaluate.py` (no core-path changes) that scores a `detect.py` CSV + `profile.json` against a per-clip ground-truth JSON. Plates are grouped by confirmed text, optionally filtered by `--min-rows`, then greedily matched one-to-one to GT by CER ≤ `--max-cer` (default 0.25). Metrics: plate exact-match rate, mean CER, precision/recall/F1; violation per-type and micro P/R/F1 where unmatched predicted plates count as FP and unmatched GT plates as FN; latency/throughput from the profile. `--init-gt` seeds a template from the most frequent confirmed plates; `--run` executes detect.py first.
- Why: additive and reversible (new files only), standard-library only, and it turns the demo into numbers for the report. Ground-truth quality is the limiting factor: the `video-2.mp4` seed lists 3 verified/high-consensus plates, so the 5 extra confirmed plates on other tracks count as spurious and depress precision — annotate all bikes in the clip before citing precision.
- Limitations: bag-of-plates matching (not per-track temporal IoU), frame-level duplicates collapsed by grouping, and `min_rows`/`max_cer` are the precision-recall knobs. Follow-up: per-track GT with frame ranges and a confusion matrix of plate errors.

## D35 — Shared runner + ByteTrack + once-per-track dedup + per-track evaluation
- Context: `detect.py` and `backend/infer.py` each carried a copy of the frame loop; bike identity was a per-frame IoU guess with no persistent ID; CSV/DB rows were written every frame (video-2: 1,852 rows, 13 bikes) and `evaluate.py` only did bag-of-plates scoring.
- Decision: (1) Extract `detection/runner.py::run_video` (+ `RunnerConfig`, `probe_source`); both entry points now call it. Orphan helpers move to `detection/orphans.py`, tracking state to `detection/tracker.py`, re-exported by `detect.py`. (2) `detection/tracker.py` wraps Ultralytics' native `BYTETracker` (no extra pass; thresholds 0.10/0.05/0.10, buffer 30+) and keeps greedy-IoU as `--tracker iou` fallback; persistent `track_id` feeds both logging and eval. (3) Dedup: the runner writes one row per `(track_id, violation)` (`--no_dedup` restores per-frame rows) and, when a later frame yields a better plate, patches the already-written row via `ViolationLogger.update_plate` / `DBLogger.update_plate`. (4) `evaluate.py` gains `--group-by {auto,plate,track}`, per-track GT (`tracks: [{track_id,text,violations,frame_start,frame_end}]`), ID-first track matching, and `dedup_metrics` (duplicate `(track,violation)` pairs). `--init-gt --tracks` exports one entry per track, including unreadable plates. (5) `verify_e2e.py` checks zero duplicate `(track,violation)` rows; new `tests/test_tracker.py`.
- Why: one loop means tracker/dedup fixes land on CLI and upload together; ByteTrack keeps IDs through 5-frame gaps and short occlusions, so dedup and per-track scoring are meaningful. Plate patching fixes the dedup trade-off where the first violating frame often precedes a readable plate.
- Measured: 120-frame multi-bike clip — 365 raw rows / 7 tracks → **7 rows / 7 tracks / 0 duplicates**; full `video-2.mp4` — 468 frames, 18 tracks, **13 dedup rows / 0 duplicates**, 3.8 fps (122.7 s, no video write). Tests: tracker 6/6, evaluate 14/14, full bundle 7/7 suites; `verify_e2e --video` 15/15 green.
- Limitations: dedup emits at first confirmation, so an unreadable plate stays blank if OCR never succeeds; the auto-generated `evaluation/ground_truth_tracks.json` (13 tracks, 6 plates) is a template, not verified truth; non-violating tracks are not in CSV/GT (only violating tracks are scored).

## D36 — Deferred plate-gated logging + collision-safe track IDs
- Context: D35 dedup emitted the first violating frame, then patched the plate if a later frame was sharper. The first row could still be blank even when a readable plate arrived a few frames later, and its evidence frame was not necessarily near the accepted plate. A `video-2.mp4` smoke also exposed duplicate `(track, violation)` rows: manual fallback IDs collided with ByteTrack's positive ID namespace, and a revived ByteTrack ID created a fresh `BikeTrack` after the old state had been retired.
- Decision: (1) Default to deferred logging: hold per-track violating snapshots (bounded by `--max_snapshots`, default 12) with one anchor per type; emit only after `loggable_plate()` accepts a plausible plate at or above `--plate_log_conf` (default 0.50). (2) Choose the violating frame nearest the accepted plate-read frame; group types sharing a frame into one row, different frames into one row each. (3) Run OCR every `--pending_ocr_every` (default 2) frames while a violation is pending instead of the normal `--ocr_every` (default 10). (4) At track end/retirement flush blank rows by default; `--drop_no_plate` drops them; `--no_dedup` forces immediate per-frame logging. (5) Move manual fallback IDs to a negative namespace so they cannot collide with ByteTrack IDs; keep short-lived retired-state tombstones (measured in processed updates) so a revived ByteTrack ID reuses the same logged/pending state.
- Why: the stored row and evidence now correspond to the same bike/moment whenever a plate becomes readable, while blanks stay explicit rather than silently losing events. The ID fixes eliminate duplicate rows without changing the positive ByteTrack IDs used by evaluation.
- Measured: `video-2.mp4`, `--frame_skip 4` (117 processed frames) — **11 rows, 6 plated, 5 explicit blanks, 0 duplicate `(track, violation)` rows**, 92.8 s. `test-video.mp4`, `--frame_skip 3` — deferred **2 rows** vs immediate `--no_dedup` **12 rows**. Tests: tracker 8/8, deferred logging 6/6; test-only verifier **8/8**. A post-D36 full `frame_skip=1` run was interrupted by a local CUDA/OCR process hang, so the 15/15 full E2E remains the pre-D36 result.
- Limitations: deferred mode increases per-track memory and OCR calls, and `plate_log_conf`/nearest-frame selection need calibration on more clips. The default blank flush is an auditability choice; use `--drop_no_plate` for strict plate-only rows.
