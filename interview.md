# Interview Prep — Automated Traffic Violation Detection System (from Zero)

> File: `interview.md` — Read top to bottom if you know **nothing** about this project.
> Goal: after this file you can give a 30-sec pitch, a 5-min demo, and survive 45+ min of technical grilling.

---

## 0. How to use this file

1. **If interview in 5 min:** read §1 + §14 (cheat sheet) + §13 (demo script).
2. **If interview in 1 hour:** read §1–§7 + §13 + §14.
3. **If viva / deep technical round:** read everything + practice answering §15 out loud.

One rule: **never say a word you can't explain.** Every jargon in this project is defined in §3. If interviewer asks "what is X?", quote that section.

---

## 1. The 30-second, 2-minute, and 5-minute answers

### 30-second pitch (memorize this)

> "I built an end-to-end AI traffic-enforcement system for Indian traffic. A single YOLOv8 model watches CCTV/video, detects bikes, helmets, bare heads, triple-riding and number plates, applies simple rules to flag No-Helmet and Triple-Riding violations, reads the number plate with OCR, stores evidence in a FastAPI + SQLite backend, and an officer verifies it on a dashboard and issues an e-challan PDF. It gets 0.88 mAP@0.5 on the 5 in-scope classes and runs on a laptop with no Docker."

### 2-minute version (add this)

- **Problem:** Traffic police can't manually watch every junction. Helmet and triple-riding violations cause deaths, and challans are paper-based and slow.
- **Input → Output:** Video file / webcam / image in → annotated video + JPEG evidence + CSV row + DB row + dashboard card + challan PDF out.
- **AI part:** One YOLOv8 model (`nc=6`), trained on ~6924 Roboflow Indian-traffic images (6390 train / 268 valid / 266 test). Transfer-learned from `yolov8n.pt`. Custom arch: C2f-FasterNet backbone + ADown downsampling + LSCD detection head.
- **Logic part:** Pure-Python rules — bare-head box present = No Helmet; triple-riding box overlapping this bike (IoU ≥ 0.20) = Triple Riding. No face-counting anymore.
- **OCR part:** EasyOCR (docs also describe PaddleOCR upgrade path) only on violation frames, with perspective rectification + 7 image variants + Indian-plate regex validation.
- **App part:** FastAPI backend (SQLite default, Postgres/Redis opt-in, JWT roles admin/officer/viewer), static HTML+JS dashboard at `/dashboard/` (Live / Violations / Search / Challans / Analytics / Citizen / Watchlist), WebSocket live feed, verified-only challans (₹1000 No Helmet / ₹2000 Triple).
- **Status:** End-to-end demoable. Known gap: no cross-frame tracking yet, so one bike logs one row per frame.

### 5-minute demo (what you click)

1. `python detect.py --model <best.pt> --source input-video.mp4 --show` → boxes appear (green helmet, red-orange bare head, deep-red triple, magenta plate).
2. Open `output/violations_log.csv` → 116 rows in the checked-in demo run (75 No-Helmet only, 40 both, 1 Triple only, 14 with plate text).
3. `uvicorn backend.main:app --reload` → open `http://localhost:8000/dashboard/` (admin/admin123) → Violations cards → open one → Verify → Issue Challan → download PDF.
4. Show Analytics (peak hours), Search with fuzzy toggle, Live page (WS badge), Watchlist/Citizen pages.
5. Close with limitations + what's next (tracking, night retrain, edge).

---

## 2. Problem statement (why this project exists)

- India has very high two-wheeler usage. Two violations kill people daily: **riding without helmet** and **triple riding** (3 people on a 2-person bike).
- Manual enforcement = policeman standing at junction, stops bike, checks, writes challan. Doesn't scale, misses night/off-peak, no evidence trail, corruption/friction.
- CCTV exists but nobody watches 24/7.
- So: **automate the loop: camera pixels → violation + plate + evidence → officer clicks Verify → e-challan PDF + notification + analytics.**
- Human stays in loop on purpose: model proposes, officer disposes. That's why challan requires `status == verified` — you never auto-fine on raw AI output.

---

## 3. Glossary — every small thing explained like you're 5

Read this if any term confuses you. Interviewers love asking "what exactly is X?".

### 3.1 Vision basics

| Term | Plain meaning | In this project |
|---|---|---|
| **Pixel / frame / FPS** | Pixel = one dot. Frame = one image. Video = frames in sequence. FPS = frames per second. | We process every Nth frame (`--frame_skip`) to save GPU. |
| **Bounding box** | Rectangle `(x1,y1,x2,y2)` around an object. x1,y1 = top-left, x2,y2 = bottom-right, in pixels. | Every bike/helmet/plate gets a box. |
| **Confidence (conf)** | Model's self-score 0–1: "how sure am I this box is real?" | Bike 0.30, helmet/bare/plate 0.15, triple 0.25. Lower = more boxes (more recall, more false alarms). |
| **Class** | Category name. | `bike, numberplate, triple riding, using mobile, with helmet, without helmet` (nc=6). |
| **nc** | Number of classes. | nc=6. |
| **Detection** | One (class + conf + box) triple. | `Detection(cls, conf, box)` dataclass in `detection/model_inference.py`. |
| **NMS (Non-Maximum Suppression)** | Model fires many overlapping boxes for same object; NMS keeps the highest-conf box and deletes others overlapping it more than a threshold. | Bikes NMS 0.45, helmets/bare 0.30. Without NMS you'd see 5 boxes on one helmet. |
| **IoU (Intersection over Union)** | Overlap metric: area(intersection) / area(union). 0 = no overlap, 1 = identical boxes. | Triple-riding box must have IoU ≥ 0.20 with *this* bike's box, else it's the neighbour bike's triple — reject it. Real triples hit ~0.8. |
| **Crop** | Cut-out sub-image. | For each bike, pad box by 12% and crop — then run helmet/plate detection *inside* crop. Why? Small heads are easier to find when you zoom into the bike. |
| **Padding** | Expand box by % before cropping so you don't cut off heads/plates at edge. | 12% for bike crop, 5% for plate crop. |
| **Coordinate systems** | Full-frame coords vs crop-relative coords. #1 bug source. | Detections inside crop are crop-relative. Must `translate_box(box, cx1, cy1)` (add crop origin) before drawing on full frame. Never detect on the annotated canvas (you'd detect your own drawings). |
| **False positive / false negative** | FP = flagged but innocent. FN = missed real violation. | Officer marks `false_positive` in dashboard; that's how we measure trust. |

### 3.2 Model metrics

| Term | Meaning | Our numbers |
|---|---|---|
| **Precision / Recall** | Precision = of all flagged, how many correct. Recall = of all real, how many found. | Tuned via conf thresholds. |
| **mAP@0.5** | Mean Average Precision at IoU≥0.5, averaged over classes. Standard object-detection score. 0–1, higher better. | **0.880** over 5 in-scope classes (bike .941 / plate .880 / triple .848 / with-helmet .837 / without-helmet .892). Overall 6-class = 0.803 but we report 0.880 because `using mobile` (0.420, rare ~8% boxes) is out of scope per D27. |
| **Confusion matrix** | Table: rows = truth, cols = prediction. Shows what gets confused with what. | `evaluation/` has model CM + violation CM scripts. |
| **Epoch / batch / imgsz** | Epoch = one full pass over training data. Batch = images per gradient step. imgsz = training resolution. | Best run: 100 epochs @640, batch 16 (T4) / 8 (low VRAM). |
| **Transfer learning** | Start from pretrained weights (`yolov8n.pt` on COCO) instead of random; matching layers copy over, custom layers init fresh. | `--pretrained yolov8n.pt` default; confirm `Transferred X/Y` with X>0. `--freeze N` freezes first N layers. |
| **Overfitting / patience** | Overfitting = memorizes train, fails on new. Patience = stop training if no improvement for N epochs. | patience 10–30. |
| **Augmentation** | Artificially vary training images (flip, HSV color, rotation, mosaic, night/rain/fog synth). | mosaic 1.0, fliplr 0.5, HSV, degrees 5, translate 0.1, scale 0.5, shear 2.0 + `training/augment_night.py` cv2 synth. |

### 3.3 YOLO + our architecture

| Term | Meaning |
|---|---|
| **YOLO (You Only Look Once)** | Single-shot detector: one neural net predicts boxes + classes in one forward pass. Fast enough for video. We use Ultralytics YOLOv8. |
| **Backbone / Neck / Head** | Backbone = feature extractor (sees). Neck = merges multi-scale features (PANet/FPN). Head = outputs boxes + classes (decides). |
| **C2f-FasterNet / PConv** | Lightweight backbone block using partial convolution — fewer FLOPs, similar accuracy. Our `training/arch/custom_modules.py`. |
| **ADown** | Efficient downsampling block (reduces resolution while keeping info). Native in Ultralytics now. |
| **LSCD head (shared-weights + GroupNorm)** | Lightweight detection head sharing weights across scales with Group Normalization — fewer params, stable on small data. |
| **ONNX / TensorRT / quantization** | Export formats for fast/edge inference (future work, ROADMAP §10). Not yet done — we run PyTorch directly. |
| **ByteTrack / OC-SORT / K-of-N** | Trackers that give each bike a persistent `track_id` across frames; confirm violation in K of N frames (e.g. 3-of-5) and log once per track. **Not yet built** — schema already has `track_id` (D02) so no migration later. Current limitation: one row per bike per frame. |

### 3.4 OCR terms

| Term | Meaning | In project |
|---|---|---|
| **OCR** | Optical Character Recognition: image → text. | EasyOCR singleton, only on violation frames (saves time). `ocr.md` describes PaddleOCR+PARSeq upgrade path with same function signature. |
| **Rectification / warp** | If plate is tilted, find its quadrilateral and warp to straight rectangle. | `rectify_plate()` — largest-quad warp, area-gated, fail-open (if fails, use original). |
| **CLAHE** | Contrast-limited adaptive histogram equalization — boosts local contrast without blowing out. | CLAHE-LAB variant in night + OCR enhance. |
| **Variants** | Try multiple preprocessed versions of plate, keep best OCR result. | 7 variants: original + rectified + lowlight + gamma + bilateral-Otsu etc. |
| **Allowlist / conf gate** | Only allow A-Z0-9; drop results with conf ≤ 0.1. | Kills garbage. |
| **Length gate** | Drop text <4 chars or <2 alnum. | Kills `LEA/FBJ` hallucinations on background (D09). Violation kept anyway — plate optional. |
| **normalize / confusion_fix** | Uppercase, strip spaces/dashes; fix look-alikes **positionally**: letter slots ↔ digit slots (`GJO1→GJ01`: O in digit slot becomes 0). Only fixes when slot type mismatches, so valid plates untouched. | Pure helpers in `utils/ocr_utils.py`, shared with backend. |
| **validate_plate / regex** | Indian format `^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$` e.g. `GJ01AB1234`. → `confirmed` else `unreadable`. | Stored as `plate_status`; officer corrects via PATCH verify. |
| **CER** | Character Error Rate — edit distance / length. Lower better. | `evaluation/ocr_eval.py` reports exact-match + CER + fixed-by-confusion count. |
| **Plate yield** | Fraction of violations with a readable plate. | Demo video: 14/116 rows have plate text (small/angled plates + motion blur = failure mode). |

### 3.5 Image/night terms

| Term | Meaning |
|---|---|
| **V-mean / brightness gate** | Mean of V channel (HSV brightness). If V < 60 → frame is "night". |
| **Gamma correction** | Brightens darks: `out = in^gamma`, gamma 0.75 brightens. |
| **Bilateral filter** | Denoises while keeping edges. |
| **Dehaze (unsharp blend)** | Light dehazing via unsharp masking, optional `--dehaze`. All fail-open, cv2-only, laptop-safe (D23). `auto` mode = zero cost on day frames. |

### 3.6 Backend/frontend terms

| Term | Meaning | In project |
|---|---|---|
| **FastAPI / uvicorn** | Python web framework / server that runs it. | `uvicorn backend.main:app --reload`. |
| **SQLite / Postgres** | Lightweight file DB / full server DB. | SQLite `violations.db` default (zero setup); `DATABASE_URL` switches to Postgres natively, no Docker (D01/D03). |
| **SQLAlchemy / model** | ORM — Python classes → DB tables. | `backend/models.py`: users, cameras, vehicles (mock RTO), violations, challans, watchlist, citizen_reports. |
| **JWT / RBAC** | JSON Web Token login; Role-Based Access Control. | Roles admin>officer>viewer; seed admin/admin123 on first run. Direct bcrypt (no passlib — D19, passlib broke on bcrypt≥4). |
| **Redis (search-cache, fail-open)** | In-memory cache. Here: caches `GET /api/violations` 30s, invalidates on ingest/verify. Fail-open = if Redis down, app still works, just slower. | `backend/cache.py` never raises (D16). `/health` reports redis on/off. |
| **Evidence storage** | Where JPEGs live. | Local dirs (`output/backend_evidence/`, `output/violations/`, `output/plates/`, `output/citizen/`) via S3-shaped `save_bytes()` so cloud can plug in later (D04). CSV kept alongside DB for offline/viva fallback (D14). |
| **REST endpoints** | HTTP verbs + URLs. POST=create, GET=read, PATCH=partial update, DELETE=delete. | See §9 table. |
| **WebSocket (WS)** | Persistent two-way connection for live push (vs polling = client asks every 8s). | `backend/live.py` in-process hub (per-camera queues + 20-msg history) + `WS /api/ws/live/{camera_id}` replays history then streams + ping. Frontend `connectLiveWS()` with poll fallback + `ws: live/polling` badge (D24). |
| **SPA** | Single-Page App — one HTML file, JS swaps views. | `frontend/` plain HTML + Tailwind CDN + vanilla JS + Chart.js, served at `/dashboard/`. No React build / no Node needed (D17). |
| **Fuzzy search** | Tolerates OCR off-by-one: Levenshtein distance ≤ max_dist + substring. | `GET /api/violations?fuzzy=true&max_dist=2`, in-Python over capped 500 rows (no pg_trgm needed) (D25). |
| **Challan lifecycle** | `detected → verified → challan issued → paid/contested → closed`. | `POST /api/challans` 400s unless verified (D12). Fines: No Helmet ₹1000 / Triple ₹2000 (Mobile removed D27). PDF multi-line + QR placeholder, no reportlab (D25). Notify console + Telegram fail-open (D25). |
| **P2-lite** | Small demoable versions of big roadmap ideas, one file `backend/routers/p2.py` (D26). | Citizen upload (open) + review queue; watchlist CRUD + `/check` + ingest-time hit; `/reid/trail?plate=` across cameras; `/summary/timeline`; `/i18n?lang=en\|hi\|gu` (8 strings); `/research/agreement` (officer-agreement vs model_version — D15 metric). |

---

## 4. Tech stack (one table)

| Layer | Choice | Why (one line) |
|---|---|---|
| Detector | Ultralytics YOLOv8, single model nc=6, custom C2f-FasterNet+ADown+LSCD | One model beats two: direct violation classes, faster, less noise (D20) |
| OCR | EasyOCR (+ rectify + 7 variants + confusion fix + regex); PaddleOCR/PARSeq = future swap, same signature | No new deps, measurable before/after (D22) |
| Image | OpenCV (cv2), NumPy, Pillow | CLAHE/gamma/bilateral/warp all cv2-only |
| Training | PyTorch, `training/train_indian_model.py`, Colab GPU | Transfer from yolov8n.pt, AdamW cosine |
| Backend | FastAPI + SQLAlchemy + SQLite (Postgres-ready) + native Redis opt-in + JWT bcrypt-direct | Zero-Docker laptop demo (D01/D03/D19) |
| Frontend | Static HTML + Tailwind CDN + vanilla JS + Chart.js at `/dashboard/` | Zero build step (D17) |
| Live | In-process WS hub | No Redis pubsub needed (D24) |
| Tests | `tests/` (violation 9, box 7, OCR/night/P2 8 pure), eval scripts | Pure-Python logic fully unit-tested |
| Docs | `flow.md` (truth), `decisions.md` D01–D27 (why), `changelog.md`, `ROADMAP.md`, `commands.txt` | Living docs; read flow.md before touching code |

Install: `requirements.txt` (ML, minimal-float for Colab) + `backend/requirements.txt` (API) kept **split** so torch vs fastapi pins don't fight (D13).

---

## 5. Dataset (know these numbers cold)

- **Source:** Roboflow Universe `dataseet-dvgk0/violation-detection-by-bikes-5ifod`, v1, CC BY 4.0. Folder `datasets/indian_traffic/`, pointer `README.dataset.txt`.
- **Split (verified on disk):** 6390 train / 268 valid / 266 test = **6924 images** (~7000).
- **Classes (nc=6, `data.yaml`):** `bike | numberplate | triple riding | using mobile | with helmet | without helmet`. Paths `./train/images` etc. (relative).
- **Key verification:** `triple riding` boxes are **whole-bike boxes** (IoU ~0.8 vs bike box) — that's why association rule uses IoU ≥ 0.20 to reject neighbour bikes.
- **Hygiene (D21):** fixed `tripple riding → triple riding`, `withouthelmet → without helmet` in YAML (indices unchanged so labels stay valid) **AND** typo-tolerant `_norm()` in code accepts both spellings — re-exports can't break pipeline. Display always shows clean names.
- **Old data (dead, on disk):** `datasets/helmet_detection/`, `face_detection/` (Vietnamese makeshift) + old helmet/face weights + YAMLs — retired, unreferenced. If asked "why keep?": history + report baseline; not loaded.
- **Phase-I baseline (retired, for comparison):** helmet mAP@0.5 ≈ 0.798 (~2.6ms); motorcyclist ≈ 0.877 (~2.8ms) — but on out-of-domain data with indirect face-count rider logic. New system replaces it.

---

## 6. Model & training

- **Script:** `training/train_indian_model.py`. **Arch:** `training/arch/enhanced_indian.yaml` (nc=6). **Custom ops:** `training/arch/custom_modules.py` (`PConv`, `C2f_FasterNet`, `LSCD_Detect`, native ADown; call `register_custom_modules()` before YOLO import or load fails).
- **Transfer:** `--pretrained yolov8n.pt` default (auto-download); matching layers transfer, custom fresh — confirm `Transferred X/Y` X>0. `--pretrained none` = scratch. `--freeze N` default 0 (try 10).
- **Defaults:** epochs 50 (80 recommended; best 100 @640), imgsz 640, batch 16 (T4) / 8 (low VRAM), patience 10–30, workers 2, AdamW lr0 0.001 cosine, mosaic 1.0, fliplr 0.5, HSV, degrees 5, translate 0.1, scale 0.5, shear 2.0; loss box 7.5 / cls 0.5 / dfl 1.5.
- **Active weights:** `training/runs/detect/indian-model-2v640/best.pt` — use as `--model` everywhere per `commands.txt`.
- **Results (quote this):** bike **0.941**, plate **0.880**, triple **0.848**, with-helmet **0.837**, without-helmet **0.892** → **5-class mean 0.880 (REPORT THIS)**. `using mobile` 0.420 excluded (rare ~8% boxes, out of scope D27). 6-class mean 0.803 — do NOT report.
- **Eval:** `training/evaluate_models.py --model … --data … [--exclude-mobile]` (P/R/mAP + per-class AP).

---

## 7. Detection pipeline (the heart — learn to whiteboard this)

```
Input (video file / webcam / image)
 → night enhance (auto: if V<60 → CLAHE-LAB + gamma 0.75 + bilateral; --dehaze opt)
 → detect bikes FULL FRAME (conf 0.30, NMS 0.45)          [Models.detect_bikes]
 → per bike: pad 12% + crop
     → detect IN CROP, same model:
         helmets (with helmet, 0.15, NMS 0.30)
         bare heads (without helmet, 0.15, NMS 0.30)
         triples (whole-bike, 0.25, no NMS)
         plates (numberplate, 0.15)
         mobiles → [] early-return (D27, saves forward pass)
     → rule check (pure Python, violation_logic.py)
     → if violation: OCR best-conf plate (rectify + upscale + 7 variants → text,conf,status)
 → draw boxes + banner on annotated canvas (clean frame used for detection!)
 → log once per bike per frame:
     default ViolationLogger → output/violations/*.jpg + plates/*_plate.jpg + violations_log.csv
     --use_db DBLogger → SQLite row + output/backend_evidence/ + CSV compat
```

Entries: `detect.py` (video/webcam loop), `test_image.py` (single image → `test_result.jpg`), `debug_test.py` (raw boxes @ conf=0.01, bypasses pipeline), `check_models.py` (YOLO info), `test.py` (CUDA check only).

Step details:

1. **Startup:** parse args (`--model --source --conf* --frame_skip --show --use_db --camera_id --model_version --night auto|on|off --dehaze --night_thresh`); `register_custom_modules()` then `Models(...)` (FileNotFoundError with train hint if missing); pick logger; open `cv2.VideoCapture` + `VideoWriter` unless `--no_save_video`/bad size.
2. **Bike detect:** `detect_bikes` filters to BIKE_CLASSES + NMS. Alias `detect_motorcycles` kept.
3. **Crop:** `process_motorcycle(frame, moto_box, ..., annotated_frame, triple_iou_thresh=0.20)` — legacy kwargs warn-ignored. Clean `frame` for detection/crop/OCR, `annotated_frame` canvas for drawing (D06 kills feedback bug where bike B's crop contained bike A's drawn boxes).
4. **In-crop:** one forward pass per category (same weights, different conf filters).
5. **Rules:** any bare box → No Helmet (direct evidence, no face math). Triple counts only if `bike_box_crop is None` or IoU(triple,bike) ≥ 0.20. Any mobile → Mobile Use (kept for compat, never fed). `_is_rider_region` (top-75%, ≥2% h, ≤35% w) only for `valid_helmet_count` display (D08 relaxed from 65%/25% after close-up helmets were rejected). Returns `ViolationResult(...)`.
6. **OCR:** best-conf plate → full-frame coords → pad 5% → clean-frame crop → `read_plate_with_conf` → `(text,conf,status)`. `read_plate()` wrapper returns text only.
7. **Draw:** bike red/orange + ⚠ label; helmets green, bare red-orange, triple deep-red, plate magenta; banner + frame counter. Evidence = annotated crop slice.
8. **Log:** CSV row has raw + valid/unhelmeted counts (posix paths, `[LOG]`); DB row has `track_id` (= moto_idx until tracker), `model_version`, `plate_status` + watchlist check + live publish (`[DBLOG]`).
9. **Loop:** every `frame_skip`-th frame; night-flagged count in summary; div-zero-guarded summary.

---

## 8. OCR deep dive (common viva topic)

- Run **only on violation frames** (perf).
- `rectify_plate()` first (largest-quad warp, area-gated, fail-open) + `enhance_lowlight()`, then 7 variants (original + rectified + enhanced + gamma + bilateral-Otsu + ...). Bounded upscale `scale = max(2, 200/h)`, capped 800×400 cubic (D11 — old code did 10× blowups, slow + worse).
- Allowlist A-Z0-9, conf > 0.1. Then normalize/confusion_fix/validate. `<4 chars` or `<2 alnum` → `""`.
- `evaluation/ocr_eval.py --csv plates.csv --imgdir output/plates` → exact + CER + fixed-count for viva before/after table.
- Failure modes: tiny/angled plates, motion blur, night glare. Mitigations: rectify + variants + regex + officer correction. Future: PaddleOCR/PARSeq swap, same signature.

---

## 9. Night mode (one paragraph)

`utils/night.py`: V-mean gate (default 60) → CLAHE-LAB + gamma 0.75 + bilateral, optional `dehaze_lite` unsharp blend. `detect.py --night auto|on|off --dehaze --night_thresh`; auto = zero-cost on day. Count in summary. Synth: `training/augment_night.py` cv2 night/rain/fog (`--src …/train/images --dst …_night/train/images --n 500`). Eval: `evaluation/day_night_eval.py --model --day --night` → bikes/violations/OCR-confirmed per mode (ROADMAP §8.3 table). Preprocessing only — no night-trained weights yet; 500–1000 real night frames + retrain = post-mid.

---

## 10. Backend API (know endpoints + schema)

Base: `uvicorn backend.main:app --reload`. SQLite `violations.db` auto-created + seed admin. `/health → {ok, db: sqlite|postgres, redis: on|off}`.

| Method + URL | What it does | Notes |
|---|---|---|
| POST /api/ingest/frame | Pipeline/DBLogger inserts a violation (watchlist check + live publish) | Called with `--use_db` |
| GET /api/violations?plate,type,camera,since,until,fuzzy,max_dist | Search, Redis-cached 30s | Fuzzy = Levenshtein OCR-tolerant |
| GET /api/violations/{id} | One row + evidence paths | — |
| PATCH /api/violations/{id}/verify | Officer: verify / false_positive + OCR correction + notify + live event | Human-in-loop |
| POST /api/challans | Issue challan, **verified-only** (400 otherwise) | Fines 1000/2000 |
| GET /api/challans, PATCH status, GET /api/challans/{id}/pdf | List / pay-contest / download PDF | Multi-line PDF + QR placeholder |
| GET /api/analytics/summary | Type/status/hour/camera aggregates (60s cache) | Powers charts + 5-KPI strip |
| POST /api/live/publish/{camera_id}, GET /api/live/status/{camera_id}, WS /api/ws/live/{camera_id} | Live hub: publish, buffer debug, stream (history replay + ping) | D24 |
| P2: POST /api/citizen/report (open), GET/PATCH /api/citizen/reports | Citizen upload → `output/citizen/` + watchlist auto-check | D26 |
| P2: GET/POST/DELETE /api/watchlist, /check | Stolen-vehicle list + check; ingest-time hit → notify | D26 |
| P2: GET /api/reid/trail?plate= | Plate trail across cameras | ReID-lite |
| P2: GET /api/summary/timeline | Violation timeline (video-summarization lite) | — |
| P2: GET /api/i18n?lang=en\|hi\|gu | 8-string UI pack | — |
| P2: GET /api/research/agreement | model_version agreement-rate table | D15 metric |

Schema (`backend/models.py`): `users(id,username,password_hash,role)` · `cameras(id,name,source,location)` · `vehicles(plate_text unique, owner mock RTO)` · `violations(id,ts,camera_id,track_id,violation_type,plate_text,plate_status,helmet_count,face_count,valid_helmet_count,unhelmeted_count,confidence,model_version,status,evidence_image,plate_image)` · `challans(violation_id,amount,status,pdf_path,created)` · `watchlist(plate_text unique,note)` · `citizen_reports(plate_text,location,image_path,status,ts)`. Track-aware + model-versioned so 3.1/retrains need no migration (D02/D15).

---

## 11. Frontend dashboard (7 views)

`frontend/` served at `/dashboard/` (+ `/static`, `/output` evidence mount — the `/output` mount fixed 404 evidence cards).

- **Live:** hero + strip + camera list/add + pause + WS-live/polling badge + 8s poll fallback.
- **Violations:** cards → modal (verify / false-positive / OCR correction / issue challan).
- **Search:** plate/type/camera/date + fuzzy toggle. Keys: `/` focus, `R` refresh, `Esc` close.
- **Challans:** list, PDF, paid/contested.
- **Analytics:** type/status/hour/camera charts (Chart.js) + 5-KPI strip (total, No Helmet, Triple, confirmed plates, False +ve — Mobile removed D27).
- **Citizen:** upload + review list. **Watchlist:** CRUD + check + ReID trace.
- UX (D18): skeleton shimmer (not spinners), toasts on every mutation, `<img onerror>` fallbacks ("no image", never broken icons), plate copy button, polling paused when tab hidden, new-violation toast only when count grows, bottom nav + safe-area mobile, sidebar desktop, reduced-motion support. JWT gate.

---

## 12. Project structure (file-by-file, one line each)

```
detect.py / test_image.py / debug_test.py / check_models.py / test.py
detection/model_inference.py  (single Models, _norm, NMS, detect_* )
detection/motorcycle_pipeline.py (process_motorcycle: crop→detect→rules→draw)
detection/violation_logic.py  (pure check_violations + ViolationResult)
utils/box_utils.py (iou, pad_box, translate_box) | ocr_utils.py (rectify/enhance/variants/normalize/confusion_fix/validate/read_plate_with_conf)
utils/night.py (brightness/is_night/enhance_frame/dehaze_lite) | logger.py (ViolationLogger CSV) | draw_utils.py
datasets/indian_traffic/data.yaml (nc=6 ACTIVE) | datasets/helmet_detection, face_detection (retired)
training/train_indian_model.py | arch/enhanced_indian.yaml | arch/custom_modules.py | evaluate_models.py [--exclude-mobile] | augment_night.py
training/runs/detect/indian-model-2v640/best.pt (ACTIVE WEIGHTS)
evaluation/confusion_matrix_models.py, confusion_matrix_violations.py, day_night_eval.py, ocr_eval.py, template
backend/main.py, models.py, schemas.py, auth.py, database.py, config.py, cache.py, storage.py, dblogger.py, live.py, notify.py, pdfutil.py, routers/{violations,ops,p2}.py, requirements.txt
frontend/index.html, styles.css, app.js
tests/test_violation_logic.py (9) test_box_utils.py (7) test_backend_32.py test_ocr_night_p2.py (8 pure)
output/violations_log.csv violations/ plates/ backend_evidence/ citizen/ annotated_output.mp4
flow.md decisions.md changelog.md ROADMAP.md commands.txt requirements.txt backend/requirements.txt .env.example violations.db
premidfyp.md/.pdf (pre-mid report) | ocr.md (Paddle upgrade note) | image*.jpg test-video.mp4 input-video.mp4
```

Supporting modules → tests map: box_utils → test_box_utils; ocr/night/pdfutil → test_ocr_night_p2; violation_logic → test_violation_logic (9/9); backend → test_backend_32 (+ py_compile).

---

## 13. How to run + demo script (copy-paste)

```bash
pip install -r requirements.txt
cd training && python train_indian_model.py --data ../datasets/indian_traffic/data.yaml --epochs 80 --batch 16 --name indian_model && cd ..
MODEL=training/runs/detect/indian-model-2v640/best.pt
python test_image.py --model $MODEL --image image1.jpg --show
python detect.py --model $MODEL --source input-video.mp4 --show
python detect.py --model $MODEL --source 0 --show --no_save_video          # webcam
python detect.py --model $MODEL --source input-video.mp4 --use_db --camera_id 1 --model_version indian-1
python detect.py --model $MODEL --source input-video.mp4 --night auto --dehaze
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload
# dashboard http://localhost:8000/dashboard/ (admin/admin123), /health
python training/evaluate_models.py --model $MODEL --data datasets/indian_traffic/data.yaml --exclude-mobile
python tests/test_violation_logic.py && python tests/test_box_utils.py && python tests/test_backend_32.py
python -c "import csv; rows=list(csv.DictReader(open('output/violations_log.csv'))); print(len(rows))"
```

Full catalogue: `commands.txt`. Login: `admin / admin123`.

**Checked-in demo numbers (quote confidently):** 116 violation rows (75 No-Helmet only, 40 both, 1 Triple only), 14 with plate text, 116 evidence JPEGs, 74 plate crops, `output/annotated_output.mp4`, 6 DB rows (3 No-Helmet detected, 2 Triple detected, 1 Triple verified).

**5-min viva flow (ROADMAP §16):** 30s junction video → live overlays → one DB row per violation (dedup story) → open evidence → verify → challan PDF → notification → analytics → night toggle.

---

## 14. Cheat sheet — one-line answers

- What? AI traffic enforcement: video → violations → plate → officer verify → challan.
- Violations in scope? No Helmet + Triple Riding. (Mobile disabled D27.)
- Model? Single YOLOv8 nc=6, 6924 images, mAP 0.880 (5-class).
- Why single model? Direct classes, faster, kills face-box + double-count noise.
- Rule? Bare box = No Helmet; triple + IoU≥0.2 = Triple.
- OCR? EasyOCR on violations only, rectify + 7 variants + regex → confirmed/unreadable, 14/116 yield.
- Night? Auto-gated CLAHE+gamma, preprocessing only.
- Backend? FastAPI + SQLite (Postgres/Redis opt-in), JWT, no Docker.
- Frontend? Static SPA at /dashboard/, 7 views.
- Challan? Verified-only, ₹1000/₹2000, PDF + notify.
- Biggest limitation? No tracking → dup rows per frame; fixed next via ByteTrack + K-of-N (schema ready).
- Why no Docker? Colab + laptop demo, zero ops; same env-var interface scales.
- Report which mAP? 0.880 (5-class), not 0.803.

---

## 15. Interview Q&A (memorize the bold lines)

### A. Project overview

**Q1. Explain your project in one minute.**
A: [Give §1 30-sec + one metric + one limitation + next step.] End with "happy to deep-dive any layer."

**Q2. What real-world problem does it solve?**
A: Manual junction enforcement doesn't scale and has no evidence trail. We automate detection + evidence + challan while keeping an officer verify step so AI never auto-fines.

**Q3. Who are the users?**
A: Traffic officers (dashboard verify/challan/analytics), admins (cameras/users), viewers (read-only), citizens (upload reports). Cameras are the sensors.

**Q4. End-to-end data flow?**
A: Whiteboard §7 diagram. Emphasize: full-frame bikes → per-bike crop → in-crop detects → pure rules → OCR-if-violation → draw → log (CSV or DB) → dashboard → verify → challan → notify.

**Q5. What did YOU build vs reuse?**
A: Reused YOLOv8/Ultralytics, EasyOCR, FastAPI, SQLAlchemy. Built: dataset migration + training config + custom arch modules, per-bike pipeline + pure violation rules, OCR upgrade (rectify/variants/confusion/regex), night preprocess + synth + evals, entire backend schema/endpoints/cache/live/notify/PDF/P2, static dashboard, tests + living docs. Be honest about reuse — integration is the contribution.

### B. Dataset

**Q6. Dataset details?**
A: Roboflow `violation-detection-by-bikes`, CC BY 4.0, 6390/268/266 = 6924, nc=6 (list them). Triple boxes verified whole-bike (IoU~0.8).

**Q7. How did you handle label typos (`tripple`, `withouthelmet`)?**
A: Fixed YAML strings (indices unchanged → labels valid) AND `_norm()` in code tolerates both — re-exports can't break us. Display always clean.

**Q8. Why switch from old Vietnamese dataset?**
A: Out-of-domain + indirect face-count rider logic → giant face boxes, double counts. Indian set has direct violation classes; presence rules replaced arithmetic.

**Q9. Train/valid/test split purpose?**
A: Train learns, valid tunes/stops (patience), test reports final unbiased mAP. Never tune on test.

### C. Model & training

**Q10. Why YOLOv8?**
A: Single-shot = one forward pass → real-time on video; Ultralytics gives training + export + tracking ecosystem; n-variant fits laptop/Colab; accuracy/speed sweet spot vs two-stage (Faster R-CNN) or older YOLO.

**Q11. What is transfer learning here?**
A: Start from `yolov8n.pt` (COCO). Matching layers copy, custom init fresh. Confirm `Transferred X/Y` X>0. Faster convergence + better small-data generalization. `--pretrained none` = scratch ablation.

**Q12. Explain your architecture (C2f-FasterNet + ADown + LSCD).**
A: Backbone C2f-FasterNet with PConv = cheaper convs; ADown = efficient downsampling; PANet/FPN neck merges scales (small helmets need high-res features); LSCD head = shared-weights + GroupNorm = fewer params, stable. Custom code in `custom_modules.py`, must `register_custom_modules()` before YOLO load.

**Q13. What are mAP, precision, recall? Your scores?**
A: Definitions §3.2. Ours: 5-class 0.880 (per-class list). Mobile 0.420 excluded — rare (~8% boxes), out of scope D27; report 0.880 not 0.803.

**Q14. Why disable `using mobile`? Isn't that cheating?**
A: No — scope decision, not metric gaming: rare class, needs more data; keeping it costs a forward pass per bike for ~0 gain. Weights unchanged (nc=6), logic rule kept (tests pass), `conf_mobile=1.0` + early-return disables. Honest reporting: disclose both means, lead with in-scope mean. Re-enable with `conf_mobile<1`.

**Q15. Confidence thresholds — how chosen?**
A: Bike 0.30 (fewer ghost bikes), helmet/bare/plate 0.15 (small objects need low gate; geometry/NMS clean up), triple 0.25. Tradeoff: lower = higher recall, more FP. Tuned on demo video + valid set; officer verify absorbs residual FP.

**Q16. What is NMS and your IoU values?**
A: §3.1. Bikes 0.45, heads 0.30 (collapses stacked heads), triples none (≤1/bike). Triple-to-bike association IoU ≥ 0.20.

### D. Pipeline & violation logic

**Q17. Why per-bike crop instead of full-frame everything?**
A: Heads/plates are tiny full-frame. Cropping = implicit zoom → higher recall. Also scopes reasoning per vehicle (whose helmet is whose).

**Q18. Why detect on clean frame, draw on canvas?**
A: Detecting on annotated canvas caused feedback — bike B's crop contained bike A's drawn boxes → ghost detections. Split (D06) fixed it.

**Q19. Explain violation rules.**
A: Bare-head box present → No Helmet. Triple box + IoU≥0.20 vs this bike → Triple Riding. Mobile rule kept but unfed. `_is_rider_region` only for display counts. Pure function → 9/9 unit tests without any model/video.

**Q20. Why IoU ≥ 0.20 for triple?**
A: Triple boxes are whole-bike; neighbour bike's triple overlaps this bike slightly. 0.20 rejects neighbours while true triples (~0.8) pass comfortably. Verified empirically.

**Q21. What was wrong with old face-count logic?**
A: `total = valid + faces` counted 1 helmeted rider as 2; giant face boxes (half-frame) + rear-facing/occluded riders broke counts. Fixed to `valid + unhelmeted`, then deleted face path entirely with single model (D05/D20).

**Q22. Coordinate bug question — how do you avoid it?**
A: In-crop = crop-relative; `translate_box(+cx1,+cy1)` before draw/save; `moto_box` stays full-frame; `bike_box_crop` = moto shifted by (−cx1,−cy1) for triple IoU.

**Q23. Biggest pipeline limitation?**
A: No tracking → one row per bike per frame (116 rows for a few bikes). Next: ByteTrack + K-of-N (3-of-5) + once-per-track_id; schema already track-ready so no migration.

### E. OCR

**Q24. How does plate reading work?**
A: Best-conf plate → full-frame → pad 5% → clean-frame crop → rectify + bounded upscale + 7 variants → EasyOCR → normalize/confusion_fix → length gate → regex → (text,conf,status). Compat `read_plate()` returns text only.

**Q25. What is confusion_fix? Example?**
A: Positional: only fix when char type mismatches slot type (digit slot vs letter slot). `GJO1→GJ01` (O in digit slot → 0) without corrupting valid plates.

**Q26. Why regex `^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$`?**
A: Indian format e.g. `GJ01AB1234` → `confirmed` else `unreadable`. Officer corrects on verify. Plate optional — violation kept regardless.

**Q27. OCR accuracy? Failure modes?**
A: Demo 14/116 yield; failures = small/angled plates + motion blur + night glare. Mitigations §8. Eval via `ocr_eval.py` (exact + CER + fixed-count). Future: PaddleOCR/PARSeq, same signature.

**Q28. Why run OCR only on violations?**
A: OCR is expensive; ~10× fewer frames need it. No point reading plates of compliant riders.

### F. Night mode

**Q29. How does night mode work?**
A: V-mean < 60 → CLAHE-LAB + gamma 0.75 + bilateral (+ opt dehaze). Auto = zero-cost day. Flags `--night auto|on|off --dehaze --night_thresh`. Preprocessing only — real night retrain is future (500–1000 frames). Synth via `augment_night.py`; eval via `day_night_eval.py`.

### G. Backend

**Q30. Backend stack? Why no Docker?**
A: FastAPI + SQLAlchemy + SQLite default; Postgres/Redis native opt-ins via env. No Docker because team runs Colab + laptops, viva on laptop, no ops capacity (D01). Same `DATABASE_URL`/`REDIS_URL` interface scales later.

**Q31. Schema? Why track_id + model_version?**
A: §10 table. `track_id` nullable (= moto_idx until 3.1 tracker, D02); `model_version` (e.g. `indian-1`) versions detectors so retrains need no backend change + enables agreement-rate metric (D15).

**Q32. Walk through verify → challan.**
A: `PATCH /verify` (officer sets verified/false_positive + corrects OCR + notify + live event) → `POST /api/challans` (400 unless verified, D12) → PDF (multi-line + QR placeholder) → notify → PATCH status paid/contested. Fines 1000/2000.

**Q33. Auth?**
A: JWT, roles admin>officer>viewer, seed admin/admin123. bcrypt direct (passlib removed — unmaintained, crashed on bcrypt≥4, D19).

**Q34. Redis role? What if Redis down?**
A: Search-cache only (30s), fail-open — `cache.py` never raises; identical results, just slower (D16). Ingest/verify invalidate `viol:` prefix. `/health` shows status.

**Q35. Storage? Why keep CSV?**
A: Local dirs via S3-shaped `save_bytes()` (D04). CSV kept alongside DB for offline analysis + viva fallback if API down; old CSVs append compatibly (D14).

**Q36. Fuzzy search?**
A: Levenshtein ≤ max_dist + substring over capped 500 rows; cache key includes flags. Handles OCR off-by-one without pg_trgm (D25).

### H. Frontend & live

**Q37. Frontend stack? Why not React?**
A: Static SPA (HTML + Tailwind CDN + vanilla JS + Chart.js), zero build, no Node in sandbox, demoable today (D17). Same API contract a React app would use — portable later.

**Q38. Pages?**
A: Live / Violations / Search / Challans / Analytics / Citizen / Watchlist (§11). Know one line each + shortcuts (`/`, `R`, `Esc`) + UX details (skeleton, toasts, onerror fallbacks, copy-plate, pause, reduced-motion).

**Q39. Live WebSocket design?**
A: In-process hub (queues + 20-msg history, drop-full fail-open); publish endpoint for inference; WS replays history then streams + 25s ping; frontend WS-with-poll-fallback + badge (D24). No Redis pubsub. Single-worker caveat.

### I. P2-lite

**Q40. What P2 features exist?**
A: Citizen upload + review, watchlist CRUD/check + ingest-time hit, ReID trail by plate, timeline summary, i18n en/hi/gu, research agreement metric — all one router, auto-created tables, no migration, laptop-demoable (D26). Full apps (PWA, ANPR alerts, HLS) = future.

### J. Testing & eval

**Q41. Test coverage?**
A: violation_logic 9/9, box_utils 7/7, ocr/night/P2 8 pure (no torch), backend py_compile + skip-clean test, eval scripts (mAP, CMs, day/night, OCR). Run commands §13.

**Q42. How do you know model improved?**
A: Per-class AP table + 5-class mean + before/after OCR table (exact/CER/fixed) + day/night yield split + officer-agreement vs model_version (research endpoint). Not just "mAP went up."

### K. Decisions & tradeoffs (shows maturity)

**Q43. Hardest bug?**
A: Annotated-canvas feedback (D06) — fix via clean/annotated split. Or triple double-count (D05). Tell as story: symptom → hypothesis → fix → test.

**Q44. A decision you'd defend?**
A: Pick any D: single model (D20), no Docker (D01), verified-only challan (D12), mobile out-of-scope (D27). Format: context → options → decision → consequence.

**Q45. What would you do with 4 more weeks?**
A: ByteTrack + K-of-N + once-per-track (3.1) first — kills the #1 limitation; then 500–1000 real night frames + retrain; then PaddleOCR swap with before/after study. All interfaces already ready.

### L. HR / viva closers

**Q46. Team split?**
A: Per ROADMAP: Himanshu AI/tracking/edge, Aryan backend/DevOps/challan, Ayush frontend/mobile/analytics (adjust to truth).

**Q47. Is this deployable?**
A: Demo-deployable on laptop (SQLite/disk, single worker). Production needs: tracking, Postgres/Redis services, multi-worker live (Redis pubsub), HLS multi-camera, edge TensorRT, night weights, RTO integration — all scoped in ROADMAP with interfaces ready.

**Q48. Ethical concerns?**
A: Never auto-fine (verified-only), evidence + confidence shown, correction path, plate-status explicit, audit via status history; privacy via local storage + roles; bias note (daytime-biased data → night work planned).

---

## 16. Viva traps — don't fall for these

1. "Your mAP is 0.803 or 0.880?" → **0.880 (5 in-scope).** Disclose 0.803 overall + why mobile excluded (D27). Hiding it looks dishonest.
2. "116 rows for a few bikes — is that a bug?" → No, known no-tracking limitation; schema ready; K-of-N is next. Don't defend dups as correct.
3. "14/116 plates — OCR broken?" → Expected on small/angled plates; plate optional by design; rectify+variants+regex+officer correction mitigate; eval quantifies.
4. "Why not Docker/React/Paddle now?" → Quote D01/D17/D22: zero-infra demo today, same interfaces scale tomorrow. Depth over feature count.
5. "Where is tracking?" → ROADMAP 3.1, deliberately after 3.2 backend (D02) so API unblocked; `track_id` already in schema.
6. "Show me the code for X" → Know paths: rules `detection/violation_logic.py:61`, NMS `detection/model_inference.py:136`, OCR `utils/ocr_utils.py`, night `utils/night.py`, WS `backend/live.py`, PDF/notify `backend/pdfutil.py`/`notify.py`, P2 `backend/routers/p2.py`.

Good luck. Breathe, whiteboard the pipeline, quote numbers, admit limitations before they ask.
