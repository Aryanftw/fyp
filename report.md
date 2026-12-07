# Automated Traffic Violation Detection and E-Challan System for Indian Roads

### A YOLOv8 + PaddleOCR + FastAPI Smart-City Enforcement Platform

---

**Final Year Project — Master Technical Report**

| Field | Detail |
|---|---|
| Project title | Automated Traffic Violation Detection and E-Challan System |
| Domain | Artificial Intelligence, Computer Vision, Smart-City Traffic Enforcement |
| Target environment | Indian two-wheeler traffic (helmet and triple-riding enforcement) |
| Team | Himanshu (AI, tracking, edge), Aryan (backend, DevOps, challan), Ayush (frontend, mobile, analytics) |
| Project guide | Dr. Patel *(as recorded in the project roadmap)* |
| Institute | [Institute Name] |
| Department | [Department Name] |
| Academic year | [YYYY–YYYY] |
| Repository | `traffic-violation-detection` |
| Active weights | `training/runs/detect/indian-model-2v640/best.pt` |
| Status | End-to-end demonstrable: video → violation → plate OCR → database → dashboard verify → challan PDF |

> **Document note.** This is the consolidated master report for the project. It merges the living documents `flow.md`, `decisions.md`, `changelog.md`, `ROADMAP.md`, `premidfyp.md`, `ocr.md`, and the source code into a single submission-ready narrative. The architecture is described formally in prose and tables throughout this report.

---

## Table of Contents

1. Abstract
2. Introduction
3. Problem Statement and Objectives
4. Scope and Contributions
5. Literature Review and Related Work
6. System Architecture
7. Technology Stack
8. Dataset and Model Training
9. Detection and Violation Pipeline
10. License-Plate Recognition (ANPR/OCR)
11. Night and Adverse-Weather Handling
12. Backend API, Database and Live Hub
13. Officer Dashboard (Frontend)
14. E-Challan Workflow
15. Extended Features (P2)
16. Testing and End-to-End Verification
17. Quantitative Evaluation and Results
18. Discussion
19. Limitations
20. Future Work
21. Conclusion
22. References
23. Appendix A — Project Structure
24. Appendix B — Setup and Reproduction Commands
25. Appendix C — Environment Variables
26. Appendix D — API Reference
27. Appendix E — Decision Log (D01–D36)
28. Appendix F — Abbreviations and Glossary

---

## 1. Abstract

Road safety enforcement in India is still largely manual. Two of the most common and most dangerous two-wheeler violations — riding without a helmet and triple riding — are visible in almost every traffic camera feed, yet continuous human monitoring of those feeds is expensive and unreliable. This project builds a complete, laptop-demonstrable enforcement loop that converts raw traffic video into verified, auditable e-challans.

The system uses a single enhanced YOLOv8 model trained on an Indian traffic dataset of 6,924 images to detect six classes: `bike`, `numberplate`, `triple riding`, `using mobile`, `with helmet`, and `without helmet`. The five in-scope classes achieve a mean **mAP@0.5 of 0.880** (bike 0.941, number plate 0.880, triple riding 0.848, with helmet 0.837, without helmet 0.892). Mobile-phone use is deliberately out of scope and disabled by default.

A per-bike crop pipeline performs a single forward pass per crop, merges full-frame detections to break detector cascades, recovers "orphan" riders whose bike box was missed, applies temporal smoothing and persistent bike association through ByteTrack, and confirms triple riding with a head-count gate. Violations trigger license-plate recognition using a recognition-only PaddleOCR fast path with a bounded full-pipeline fallback, two-line plate reassembly, Indian-format validation, plate-to-bike association, and sharpness-weighted cross-frame consensus.

The service layer is a FastAPI application with JWT authentication and role-based access control, a SQLite default database (PostgreSQL-ready), optional Redis caching, a WebSocket live hub, a real PDF e-challan generator, and a zero-build static officer dashboard with five operational views. The pre-D36 full pipeline was verified end-to-end at **15/15 checks green**, and the current test-only verifier passes **8/8** checks. The shared runner logs once per tracked bike/violation: on a 468-frame test clip it produced **13 deduplicated rows across 18 tracks with zero duplicate `(track, violation)` rows** in **122.7 s / 3.8 fps**. A newer deferred mode holds a violation until OCR accepts a plausible plate, then writes the nearest violating frame; a 117-frame smoke produced **11 rows (6 plated, 5 blank) with zero duplicates**. The three manually verified plates from the earlier evaluation remain **3/3 exact matches (CER 0.000)**.

**Keywords:** traffic violation detection, YOLOv8, number-plate recognition, PaddleOCR, two-line Indian plates, FastAPI, e-challan, smart city, computer vision.

---

## 2. Introduction

### 2.1 Background

Indian urban traffic is dominated by two-wheelers. Enforcement of helmet laws and triple-riding rules depends on physical checkpoints or manual review of CCTV footage. Both approaches scale poorly: a single junction can generate tens of thousands of frames per hour, and an officer cannot watch every feed. Automated vision-based enforcement offers a way to surface only the frames that matter, attach evidence, recognise the plate, and route the case to a human verifier.

The core technical difficulty is not detecting a motorcycle in isolation. It is building a *reliable chain* from a noisy frame to a legally usable record:

1. Detect the bike and the violation evidence at video scale.
2. Avoid false positives caused by occlusion, stacked detections, or detector cascades.
3. Read a small, angled, often two-line Indian number plate.
4. Attach the correct plate to the correct bike.
5. Persist evidence and metadata.
6. Let a human verify or reject the case.
7. Issue a challan only after verification.

This project implements that entire chain.

### 2.2 Motivation

The project began from a Phase-I prototype built on dual YOLO models and indirect face-counting heuristics over out-of-domain Vietnamese data. That prototype suffered from giant face boxes, double-counted helmets, duplicate per-frame records, and poor plate reads. The Phase-II work described here replaces the fragile heuristics with direct evidence classes, a single model, a real backend, and measurable evaluation.

### 2.3 Project Aim

To design, implement, and evaluate an end-to-end, deployable traffic-violation enforcement system for Indian two-wheeler traffic that detects helmet and triple-riding violations, recognises Indian number plates, supports officer verification, and generates e-challans.

---

## 3. Problem Statement and Objectives

### 3.1 Problem Statement

Given a traffic video or camera stream, automatically identify two-wheeler violations (No Helmet, Triple Riding), extract the offending vehicle's number plate, store verifiable evidence, and present the case to an officer for one-click verification and challan generation — while keeping false positives low enough for human review and keeping the system runnable on commodity hardware without Docker or cloud infrastructure.

### 3.2 Primary Objectives

| # | Objective | Outcome |
|---|---|---|
| O1 | Train a single Indian-traffic detector covering bikes, plates, helmets, triple riding | Enhanced YOLOv8n, nc=6, 5-class mAP@0.5 = 0.880 |
| O2 | Build a robust per-bike violation pipeline | Presence-rule logic + crop pass + full-frame merge + orphan recovery + ByteTrack |
| O3 | Recognise Indian number plates, including two-line plates | PaddleOCR rec-only fast path + bounded fallback + line merge + validation |
| O4 | Provide a persistent backend and evidence store | FastAPI + SQLAlchemy + SQLite/PostgreSQL + local evidence |
| O5 | Provide an officer dashboard for verification | Five-view static SPA at `/dashboard/` |
| O6 | Implement a verified-only e-challan workflow | PDF generation, notifications, paid/contested lifecycle |
| O7 | Verify the system end-to-end and measure it | 8/8 test-only checks now; pre-D36 15/15 full E2E, clip-level eval, latency profile |
| O8 | Keep the system reproducible and documented | Living docs, decision log, command catalogue, this report |

### 3.3 Secondary Objectives

- Night/adverse-weather preprocessing with automatic brightness gating.
- Live WebSocket updates with polling fallback.
- Fuzzy plate search tolerant of OCR errors.
- Backend compatibility endpoints for citizen reporting, stolen-vehicle watchlist, and cross-camera plate trail (not exposed in the current dashboard).
- Multi-language UI strings (English, Hindi, Gujarati).
- Model-versioned records to support iterative retraining.

---

## 4. Scope and Contributions

### 4.1 In Scope

- Indian two-wheeler traffic.
- Violations: **No Helmet** and **Triple Riding**.
- Number-plate detection and OCR.
- Video file, webcam, and uploaded-video inference.
- Officer verification, evidence storage, challan PDF.
- Analytics and fuzzy plate search.
- Night preprocessing (not night-specific retraining).

### 4.2 Out of Scope (Deliberate)

| Item | Reason |
|---|---|
| `using mobile` enforcement | Rare class (~8% of boxes, AP@0.5 0.420); disabled by default (D27) |
| Seatbelt, signal jump, wrong-way, overspeeding | Requires additional labelled data/calibration; listed as future work |
| Real night-time retraining | Requires 500–1,000 real night frames; preprocessing implemented instead |
| Multi-camera management, Citizen/Watchlist/ReID UI | Removed from the current single-camera dashboard; backend compatibility endpoints remain |
| Docker / Kubernetes | Team constraint; native services chosen (D01) |
| Edge TensorRT deployment | Future work |
| Multi-camera HLS ingest | Future work |

### 4.3 Key Contributions

1. **Single-model direct-evidence design** replacing indirect face-count heuristics.
2. **Cascade-breaking inference**: full-frame detection merged into per-bike crops, plus synthetic "orphan" bikes for missed bike boxes.
3. **Evidence-gated violation logic**: rider-region filtering, cross-class helmet resolution, triple head-count confirmation.
4. **Two-line Indian plate handling** with order-aware line merging.
5. **Recognition-only OCR fast path** with bounded fallback and track plate-lock: 592 s → 146.8 s on a 468-frame clip; the later shared runner plus dedup path measured 122.7 s on the same clip without annotated-video writing.
6. **Complete service layer** with auth, roles, verified-only challans, PDF, live updates.
7. **Persistent tracking and dedup**: ByteTrack IDs, once-per-track logging, and late-read plate patching across CSV and DB rows.
8. **Measurable evaluation**: unit tests, 8/8 test-only checks, pre-D36 15/15 full E2E, clip-level plate/violation/track/dedup metrics.
9. **Deferred plate-gated logging**: hold a violating track until a plausible plate is accepted, then emit the nearest violation frame; blank fallback at track end unless dropped.
10. **Living engineering documentation** with a 36-entry decision log.

---

## 5. Literature Review and Related Work

### 5.1 Object Detection

YOLO-family detectors provide a strong accuracy/latency trade-off for real-time traffic scenes. YOLOv8 introduces an anchor-free decoupled head and CSP-style feature fusion. This project uses an enhanced YOLOv8-nano backbone inspired by recent efficiency work:

- **FasterNet / PConv** blocks reduce redundant spatial computation.
- **ADown** downsampling preserves small-object information better than plain strided convolution — important for distant number plates and helmets.
- **LSCD detection head** shares weights across scales with GroupNorm, improving stability at small batch sizes.

The baseline YOLOv8n is retained as the transfer-learning source (`yolov8n.pt`), with custom layers initialised fresh.

### 5.2 Traffic-Violation Detection

Most published helmet-detection work treats helmets as an isolated classification problem and infers riders with face detection. That approach fails when riders are rear-facing, occluded, or when the face detector emits oversized boxes. This project instead uses a dataset that labels the violation directly (`with helmet`, `without helmet`, `triple riding`), so the model emits evidence rather than a proxy. This follows the broader trend toward end-to-end task-specific detection.

### 5.3 License-Plate Recognition

Classical ANPR pipelines use a detector followed by a recognition network (CRNN, LPRNet, or transformer-based sequence models). Indian plates are challenging because:

- They are often **two-line** (`MP 04 Z` / `R 7493`).
- They are small relative to the frame.
- They are angled and motion-blurred.
- They include legacy 1–3 letter series and the newer BH series.

This project uses **PaddleOCR** for recognition. The full PaddleOCR pipeline (text detection + recognition) is accurate but slow on tight crops (~1.04 s/call). The system therefore uses `paddleocr.TextRecognition` (recognition-only) on tight plate lines (~100–180 ms/line), with the full pipeline kept as a bounded fallback. **PARSeq** is available as an opt-in recognition engine but is disabled by default after it produced high-confidence hallucinations and GPU contention.

### 5.4 Tracking and Temporal Consistency

ByteTrack and OC-SORT are the standard multi-object trackers for surveillance. The system now uses Ultralytics' native ByteTrack adapter by default, with a greedy-IoU tracker retained as a fallback (`--tracker iou`). The tracker is responsible for:

- Majority-vote smoothing of helmet/no-helmet flicker.
- Carrying head detections across 1–3 frame detector gaps.
- Assigning persistent `track_id`s for deduplication.
- Throttling and locking OCR per track.
- Cross-frame plate consensus.

### 5.5 E-Governance and E-Challan

The backend mirrors a typical e-governance workflow: detection → human verification → challan → payment/contestation. It enforces a **verified-only** transition to prevent automatic fines on raw model output, which is both an ethical and a practical requirement.

---

## 6. System Architecture

### 6.1 Architectural Style

The system is organized into five layers, and each concern is independently replaceable. The ingestion layer abstracts video files, webcam indices, and uploaded clips behind a single camera-source interface. The AI inference layer applies optional low-light preprocessing, runs the enhanced YOLOv8 detector, maintains per-bike tracks, and invokes the OCR subsystem. The service layer exposes REST and WebSocket interfaces, enforces JWT authentication and role-based access control, provides optional Redis caching, and generates challan PDFs and notifications. The data layer stores records in SQLite by default (with PostgreSQL as an opt-in) and stores evidence images on local disk. The presentation layer contains the officer dashboard, which consumes the same API contract. Citizen, watchlist, and ReID backend endpoints remain available but are not exposed in the current dashboard.

| Layer | Principal components | Responsibility |
|---|---|---|
| Ingestion | Video file, webcam, upload handler, camera-source abstraction | Acquire frames and normalize input sources |
| AI inference | Night/dehaze preprocessing, enhanced YOLOv8, ByteTrack, PaddleOCR | Detect violations and recognize plates |
| Service | FastAPI, JWT/RBAC, REST API, WebSocket hub, Redis cache, PDF/notify | Expose business operations and events |
| Data | SQLite or PostgreSQL, local evidence store | Persist records and evidence |
| Presentation | Officer dashboard (five views) | Human verification, search, and challan workflow |

The flow of control between layers is strictly one-directional for inference (ingestion to AI to service to data) and request-response for presentation, with the WebSocket hub pushing service events back to the dashboard.

### 6.2 End-to-End Data Flow

The end-to-end processing sequence is summarized below. Each stage is deterministic and fail-open where appropriate, so a failure in enhancement, OCR, or logging does not abort the run.

| Stage | Operation | Output |
|---|---|---|
| 1 | Read the next frame and estimate mean brightness | Frame with night flag |
| 2 | If the frame is dark, apply CLAHE, gamma, bilateral filtering, and optional dehaze | Enhanced frame |
| 3 | Run the full-frame YOLO pass at 832 px | Bikes, helmets, bare heads, plates, triples |
| 4 | If no bikes are found, retry at reduced confidence and reconstruct orphan bikes from heads or triples | Candidate bike boxes |
| 5 | Match candidate bikes to existing tracks by box IoU | Track assignments |
| 6 | For each bike, pad and crop; run the crop pass unless the bike is large | Per-bike detections |
| 7 | Merge full-frame detections into the crop and resolve helmet/no-helmet conflicts | Evidence set for this bike |
| 8 | Apply presence-rule violation logic, rider-region filtering, and triple confirmation | Violation verdict |
| 9 | If violated, associate a plate box to this bike and apply geometry/colour gating | Accepted plate crop |
| 10 | Run recognition-only OCR, two-line splitting, bounded fallback, validation, and consensus | Plate text and status |
| 11 | Draw annotations, save evidence, and write a row to CSV and/or the database | Annotated frame and record |

The record is then available to the dashboard, API consumers, and the challan workflow.

### 6.3 Inference Pipeline (Detailed)

The pipeline uses two complementary detection passes, followed by rule evaluation and evidence extraction.

| Pass | Step | Operation | Decision or condition |
|---|---|---|---|
| Full frame | 1 | `detect_all` at 832 px | Produces bikes, helmets, bare heads, plates, triples |
| Full frame | 2 | Bike acceptance | Default confidence 0.35; fallback at 0.4× confidence when empty |
| Per bike | 3 | Pad and crop | 12% padding around the bike box |
| Per bike | 4 | Crop-pass decision | Skip if bike short side ≥ 18% of frame short side |
| Per bike | 5 | Crop YOLO | Upscaled pass for small or distant bikes |
| Per bike | 6 | Merge | Full-frame detections are shifted into crop coordinates and merged by class |
| Per bike | 7 | Conflict resolution | Cross-class helmet/no-helmet NMS at IoU 0.5 |
| Rules | 8 | Rider-region filter | Centre in top 75%, height ≥ 2%, width ≤ 60% of crop |
| Rules | 9 | No Helmet | Any valid bare-head box in the rider region |
| Rules | 10 | Triple Riding | Triple box with IoU ≥ 0.45 and area ≥ 0.35× bike |
| Rules | 11 | Triple confirmation | At least 3 heads, or triple confidence ≥ 0.90 with ≥ 1 head |
| Evidence | 12 | OCR trigger | Only when a violation survives confirmation |
| Evidence | 13 | Output | Annotated frame, evidence crop, plate crop, and log row |

### 6.4 Deployment View

The default deployment is a single host (a laptop or demonstration machine). One Uvicorn process serves the FastAPI application, the static dashboard at `/dashboard/`, and the evidence directory under `/output/`. Records are written to a local SQLite file, evidence and annotated videos are written to local disk, and the live hub runs inside the same process.

| Component | Default | Optional upgrade |
|---|---|---|
| Application server | Uvicorn, single process | Multiple workers behind a reverse proxy |
| Database | SQLite (`violations.db`) | PostgreSQL via `DATABASE_URL` |
| Cache | In-process, disabled | Redis via `REDIS_URL` |
| Evidence storage | Local `output/` directory | S3-compatible object storage |
| Live updates | In-process WebSocket hub | Redis pub/sub for multi-worker |

The default topology is intentionally zero-setup: SQLite file database, local evidence directory, and an in-process live hub. PostgreSQL and Redis are opt-in through environment variables, with identical application interfaces.

### 6.5 Database Entity-Relationship Model

The relational schema is track-aware and model-versioned so that detector upgrades and future tracking work do not require a schema migration.

| Entity | Key fields | Relationships |
|---|---|---|
| `users` | `id`, `username`, `password_hash`, `role` | Authorizes officer and admin actions |
| `cameras` | `id`, `name`, `source`, `location` | One camera has many violations |
| `vehicles` | `id`, `plate_text`, `owner` | Mock RTO lookup for challans |
| `violations` | `id`, `ts`, `camera_id`, `track_id`, `violation_type`, `plate_text`, `plate_status`, `helmet_count`, `face_count`, `valid_helmet_count`, `unhelmeted_count`, `confidence`, `model_version`, `status`, `evidence_image`, `plate_image` | Belongs to a camera; may yield challans |
| `challans` | `id`, `violation_id`, `amount`, `status`, `pdf_path`, `created` | References one violation |
| `watchlist` | `id`, `plate_text`, `note`, `created` | Backend compatibility table; not exposed in the current dashboard |
| `citizen_reports` | `id`, `plate_text`, `location`, `image_path`, `status`, `ts` | Backend compatibility table; not exposed in the current dashboard |

The principal relationships are: one camera to many violations (`cameras.id → violations.camera_id`), and one violation to zero or more challans (`violations.id → challans.violation_id`). Watchlist and citizen-report records are independent reference tables that participate in workflow checks rather than strict foreign-key hierarchies. The current single-camera dashboard does not expose camera management, citizen reporting, watchlist, or ReID screens; their backend endpoints remain for compatibility.

### 6.6 Request-Side Flow (Officer)

The officer-facing request sequence is as follows.

1. The officer signs in through the dashboard, which sends `POST /api/auth/login`; FastAPI verifies the bcrypt hash and returns a JWT.
2. The dashboard requests `GET /api/violations`; FastAPI queries the database and returns rows with evidence URLs.
3. The officer opens a violation detail, inspects the evidence and plate crop, and chooses verify or false-positive.
4. The dashboard sends `PATCH /api/violations/{id}/verify`; FastAPI updates the status and, when supplied, the corrected plate, then emits a live event and a notification.
5. The officer issues a challan; the dashboard sends `POST /api/challans`. FastAPI rejects the request unless the violation is verified, creates the challan, and publishes an event.
6. The PDF endpoint loads the stored evidence and returns a generated challan PDF for download.
7. The dashboard refreshes the affected view after each mutation, so verification and challan state are immediately visible.

---

## 7. Technology Stack

### 7.1 Core Stack

| Layer | Technology | Role | Notes |
|---|---|---|---|
| Language | Python 3.13 | All ML/backend code | UTF-8 mode required on Windows |
| Detection | Ultralytics YOLOv8 | Object detection/training | Enhanced nano architecture |
| Deep learning | PyTorch, TorchVision | Model runtime/training | CUDA optional |
| Vision | OpenCV | Frame I/O, drawing, preprocessing | Night, rectification, variants |
| Numerics | NumPy | Arrays/metrics | — |
| OCR primary | PaddleOCR (`TextRecognition`) | Recognition-only plate reads | ~100–180 ms/line |
| OCR fallback | PaddleOCR full pipeline | Detect + recognise | Bounded, one variant |
| OCR optional | PARSeq (torch hub) | Sequence recognition | Off by default |
| Web framework | FastAPI | REST + WebSocket | Auto OpenAPI docs |
| Server | Uvicorn | ASGI server | No Docker |
| ORM | SQLAlchemy | Persistence | Track-aware schema |
| Database | SQLite / PostgreSQL | Storage | SQLite default |
| Cache | Redis (optional) | 30 s search cache | Fail-open |
| Auth | PyJWT + bcrypt | JWT + password hashing | Direct bcrypt, no passlib |
| Validation | Pydantic v2 | Schemas | `protected_namespaces` fix |
| Frontend | HTML + Tailwind CDN + vanilla JS | Officer SPA | No build step |
| Charts | Chart.js (CDN) | Analytics | — |
| PDF | Custom generator | E-challan | No reportlab |
| Testing | pytest + custom runners | Unit/E2E | 6 suites |
| Dataset | Roboflow Indian traffic | Training | 6,924 images |
| Docs | Markdown | Living docs | This report |

### 7.2 Why These Choices

- **Ultralytics YOLOv8**: mature training/inference API, easy custom architecture, strong small-object performance at 832 px.
- **PaddleOCR**: built-in text handling, strong on Indian plates; recognition-only mode removes the redundant detector on tight crops.
- **FastAPI**: typed schemas, automatic docs, async WebSocket support, minimal setup.
- **SQLite default**: zero infrastructure for a demo/viva; PostgreSQL via one environment variable.
- **Static SPA**: no Node toolchain, no build step, still professional and mobile-friendly.
- **No Docker**: team constraint; native services are sufficient and easier to demonstrate.

### 7.3 Repository Dependencies

ML/runtime (`requirements.txt`): `ultralytics`, `torch`, `torchvision`, `opencv-python`, `numpy`, `pillow`, `pyyaml`, `matplotlib`, `scikit-learn`, `tqdm`, `paddlepaddle`, `paddleocr`, `pytorch-lightning`, `timm`, `einops`, `nltk`, `fastapi`, `uvicorn[standard]`, `sqlalchemy`, `pydantic>=2`, `pyjwt`, `bcrypt`, `python-multipart`, `psycopg[binary]`, `redis`, `pytest`.

Backend-only (`backend/requirements.txt`): `fastapi`, `uvicorn[standard]`, `sqlalchemy`, `pydantic>=2`, `pyjwt`, `bcrypt`, `python-multipart`, `psycopg[binary]`, `redis`.

---

## 8. Dataset and Model Training

### 8.1 Dataset

| Property | Value |
|---|---|
| Source | Roboflow Universe project `violation-detection-by-bikes` (v1, CC BY 4.0) |
| Local path | `datasets/indian_traffic/` |
| Train / Valid / Test | 6,390 / 268 / 266 |
| Total images | **6,924** |
| Classes (nc=6) | bike, numberplate, triple riding, using mobile, with helmet, without helmet |
| Label paths | `./train/images`, `./valid/images`, `./test/images` |

**Dataset hygiene.** The Roboflow export used the typos `tripple riding` and `withouthelmet`. These were corrected in `data.yaml` without changing class indices, and a typo-tolerant `_norm()` function in code accepts both spellings so re-exports cannot break the pipeline (D21).

**Key verification.** Triple-riding boxes are whole-bike boxes, not rider boxes (IoU ≈ 0.8 against the corresponding bike box). The association rule therefore uses an IoU threshold against the bike box rather than a head count alone.

### 8.2 Model Architecture

The model is an enhanced YOLOv8-nano (`training/arch/enhanced_indian.yaml`):

- **Backbone:** Conv stem → `C2f_FasterNet` blocks with `ADown` downsampling.
- **Neck:** PANet/FPN bidirectional fusion using the same efficient blocks.
- **Head:** `LSCD_Detect`, shared weights across P3/P4/P5 with GroupNorm.
- **Scale:** nano (depth 0.33, width 0.25, max channels 1024).
- **Classes:** 6.

The forward computation proceeds through the following stages:

1. A 640×640 input is passed through a convolutional stem.
2. Three `C2f_FasterNet` stages with `ADown` downsampling produce the P3, P4, and P5 feature maps.
3. An SPPF block aggregates the deepest features.
4. The FPN pathway upsamples and concatenates P4 and P3 features.
5. The PAN pathway downsamples and concatenates features back toward P5.
6. The `LSCD_Detect` head consumes the P3, P4, and P5 features with shared weights and GroupNorm.
7. The head emits six-class bounding-box predictions at each scale.

Custom modules (`training/arch/custom_modules.py`) implement `PConv`, `C2f_FasterNet`, `LSCD_Detect`, and register them before YOLO import. `ADown` is native to the Ultralytics version used.

### 8.3 Training Recipe

| Setting | Value |
|---|---|
| Script | `training/train_indian_model.py` |
| Transfer learning | `yolov8n.pt` (explicit, auto-downloaded) |
| Epochs | 50 default; 80 recommended; best run 100 |
| Image size | 640 |
| Batch | 16 (GPU) / 8 (low VRAM) |
| Optimizer | AdamW, lr0 0.001, cosine schedule |
| Augmentation | Mosaic 1.0, horizontal flip 0.5, HSV, degrees 5, translate 0.1, scale 0.5, shear 2.0 |
| Loss weights | box 7.5, cls 0.5, dfl 1.5 |
| Patience | 10–30 |
| Active run | `training/runs/detect/indian-model-2v640` |

### 8.4 Model Results

Per-class AP@0.5 from the 100-epoch 640 run (`evaluate_models.py --exclude-mobile`):

| Class | AP@0.5 | In scope |
|---|---:|---|
| bike | 0.941 | Yes |
| numberplate | 0.880 | Yes |
| triple riding | 0.848 | Yes |
| with helmet | 0.837 | Yes |
| without helmet | 0.892 | Yes |
| **Mean (5 in-scope)** | **0.880** | **Reported** |
| using mobile | 0.420 | No (D27) |
| Mean (6 classes) | 0.803 | Not reported |

The five in-scope classes are consistently strong, with the lowest class (with helmet, 0.837) still above 0.83 and the highest (bike, 0.941) near saturation. The out-of-scope mobile class is the clear outlier and is excluded from the reported mean.

**Phase-I baseline (retired).** Helmet model mAP@0.5 ≈ 0.798 and motorcyclist model ≈ 0.877 on out-of-domain Vietnamese data using indirect face counting. The Phase-II single model is both simpler and better aligned with Indian traffic.

### 8.4.1 Confusion Matrix

![YOLOv8 model confusion matrix on the held-out test split](evaluation/report_figures/fig_model_confusion_matrix.png)

**Figure 8.1.** YOLOv8 confusion matrix on the held-out test split (266 images, 615 instances): raw counts (left) and column-normalised values (right). Rows are predicted classes and columns are ground-truth classes (Ultralytics convention). The `background` row/column captures false positives and missed objects. This figure is for per-class error analysis only; the reported accuracy figure remains the five-class validation mean in the table above. `using mobile` remains out of scope (D27).

### 8.5 Training and Evaluation Tooling

- `training/evaluate_models.py` — precision/recall/mAP and per-class AP.
- `evaluation/confusion_matrix_models.py` — model confusion matrix (YOLO outputs).
- `evaluation/report_model_confusion.py` — report-ready model confusion matrices: raw, column-normalised, combined; writes metrics CSV + caption Markdown.
- `evaluation/confusion_matrix_violations.py` — violation-level confusion matrix from labelled test images.
- `evaluation/report_binary_confusion.py` — report-ready binary matrices from a `gt_*` / `pred_*` results CSV.
- `evaluation/day_night_eval.py` — day vs night yield and OCR-confirmed split.
- `evaluation/ocr_eval.py` — plate exact match, CER, confusion-fix count.
- `evaluate.py` — clip-level end-to-end evaluation (D34).

---

## 9. Detection and Violation Pipeline

### 9.1 Full-Frame Detection

The model runs once on the full frame at `imgsz=832` (training was at 640; 832 recovers small video objects). Per-class confidence defaults (CLI):

| Class group | Threshold |
|---|---:|
| bike | 0.35 (fallback 0.05–0.14) |
| with helmet | 0.30 |
| without helmet | 0.28 |
| triple riding | 0.30 |
| number plate | 0.34 |
| using mobile | 1.0 (disabled) |

If no bikes are found, the pipeline retries at `conf × 0.4` (floor 0.05) and merges any classes the first pass found. Optionally `--low_merge` always merges a low-confidence bike pass.

### 9.2 Cascade Breaker: Full-Frame → Crop Merge

A common failure of crop-only pipelines is a slightly misplaced bike box: the head or plate falls outside the crop, so the violation disappears. This project runs a full-frame pass for every class and then **merges those detections into each crop** (centre-inside test, shift to crop coordinates, per-class NMS). A head or plate found at full-frame scale therefore survives even if the crop-scale pass missed it.

For large/near bikes the crop pass is skipped (`crop_skip_frac = 0.18` of frame short side): the full-frame 832 pass already resolves them, and a second forward pass is redundant. Small/distant bikes still get an upscaled crop pass (`MIN_CROP_DIM = 320`).

### 9.3 Orphan Recovery

If the bike detector misses a bike entirely, its rider's head and the plate still exist. `find_orphans()` synthesises a bike box under any high-confidence head that is not inside a detected bike, and also adopts whole-bike triple boxes without a parent bike. This recovers violations that the old pipeline dropped. A pedestrian guard (`--orphan_conf`, default 0.45) prevents lone walking heads from becoming fake bikes.

### 9.4 Per-Bike Crop Detection

`process_motorcycle()` pads the bike box by 12%, crops from the **clean** frame (drawing happens on a separate canvas, D06), and runs a single forward pass at the lowest per-class threshold. Detections are split per class with per-class NMS:

- helmets/no-helmets: NMS 0.30, then cross-class resolution at IoU 0.50;
- triple boxes: NMS 0.50, area ≥ 0.35 × bike area;
- plates: NMS 0.45.

Cross-class resolution prevents the same head from firing both "with helmet" and "without helmet". The winner is the higher-confidence box.

### 9.5 Violation Rules (Pure Logic)

`detection/violation_logic.py` contains no model dependency and is unit tested independently.

| Violation | Rule |
|---|---|
| No Helmet | Any `without helmet` box in the rider region |
| Triple Riding | Triple box with IoU ≥ 0.45 against this bike AND area ≥ 0.35 × bike area |
| Mobile Use | Any mobile box (rule retained for compatibility; never fed boxes) |

The rider-region gate (`_is_rider_region`) requires the box centre in the top 75% of the crop, height ≥ 2% of crop height, and width ≤ 60% of crop width. It filters tail-lights, reflectors, and torso-sized ghosts.

**Triple confirmation gate.** Because the triple class fires on couples and backpacks, a triple violation is kept only if either:

- at least 3 rider-region heads are present (`helmet + no-helmet`), or
- the triple box confidence is ≥ 0.90 and at least one real head exists.

This removed the roughly 80% triple false-positive rate observed on early video runs.

### 9.6 Temporal Smoothing and Tracking

Tracking is implemented in `detection/tracker.py`. The default backend is Ultralytics' native ByteTrack (`--tracker bytetrack`), which associates every detection box and maintains a persistent `track_id` through short detector gaps. A greedy box-IoU tracker (`--tracker iou`, threshold 0.30) is retained as a dependency-light fallback, and `--tracker none` disables association. ByteTrack association requires the `lap` package, now pinned in `requirements.txt`.

Each track keeps a sliding window of the last five raw violation sets and displays the strict-majority verdict. New tracks show the raw verdict so onset stays responsive. The tracker also:

- **Carries head boxes** across 1–3 frame detector gaps with confidence decay (0.90^age), so evidence does not blink.
- **Collects plate reads** (up to 30) and computes a sharpness/confidence-weighted consensus.
- **Throttles OCR** per track (`--ocr_every`, default 10).
- **Locks the plate** after 3+ agreeing reads, a plausible plate, and confidence ≥ 0.82 (D33).
- **Supplies the persistent ID** used by once-per-track deduplication (D35).
- **Holds deferred evidence** in a bounded per-track snapshot deque until a plate is accepted (D36).
- **Keeps IDs collision-free**: ByteTrack owns positive IDs, while manual fallback IDs are negative; short-lived retired-state tombstones let a revived ByteTrack ID reuse its logged/pending sets instead of creating a duplicate track.

Tracks are dropped after `--smooth_missed` (default 5) frames without a match; ByteTrack's own buffer is set to `max(30, smooth_missed × 5)` so IDs survive longer occlusions. Retired states are retained long enough for ByteTrack to revive them safely, then pruned to bound memory. `--smooth_window 0` disables verdict smoothing but tracking still supplies IDs.

### 9.7 Evidence and Logging

For each violation, the pipeline:

1. Draws the bike box and violation banner, helmet boxes (green), bare heads (red), triple boxes (only when confirmed), and the plate box.
2. Saves the annotated bike crop as evidence.
3. Saves the plate crop when a plate was accepted.
4. Writes one row to CSV (`violations_log.csv`) and/or the database.

The canonical CSV has 17 columns and is shared by the CSV logger and DB logger, eliminating a historical column-shift bug that could put `"No Helmet"` into `plate_text` (D29).

Logging is deduplicated by default (D35): a row is written only for the first occurrence of each `(track_id, violation)` pair. Deferred plate-gated logging is now the default (D36). The runner stores each violating frame (bounded to `--max_snapshots`, default 12) with its bike crop and counts, but does not write a row until the track has a plausible plate at or above `--plate_log_conf` (default 0.50). It then writes the violating frame **nearest to the accepted plate-read frame**, so the row and evidence correspond to the same bike. Multiple violation types on the same chosen frame share one row; types on different frames get one row each. While a violation is pending, OCR runs every `--pending_ocr_every` frames (default 2) instead of the normal `--ocr_every`, improving the chance of capturing a plate on a short pass.

At track retirement or end-of-video, any still-unplated violation is flushed as a blank-plate row by default; `--drop_no_plate` drops it instead. This policy favours auditability (no silent data loss) while making blank rows explicit. When a later frame produces a sharper OCR read, the emitted row is still patched through `ViolationLogger.update_plate` or `DBLogger.update_plate`, so the plate improves without creating duplicate records. `--no_dedup`, and the **log every frame (no dedup)** checkbox on the upload form, force immediate per-frame rows for diagnostics.

---

## 10. License-Plate Recognition (ANPR/OCR)

### 10.1 Evolution of the OCR Subsystem

| Stage | Design | Problem solved | Cost |
|---|---|---|---|
| Phase I | EasyOCR, five variants | Baseline | Hallucinations, weak on angles |
| D22 | Rectify + 7 variants + confusion fix | Angled/low-light plates | Still EasyOCR-bound |
| Paddle upgrade | PaddleOCR + PARSeq ensemble | Better Indian plate accuracy | Full detect+rec ~1.04 s/call |
| D32 | Order-aware two-line merge | Two-row plates read as one row | Small |
| D33 | Recognition-only fast path + bounded fallback + plate lock | 592 s for 468 frames | 146.8 s |
| Current | Rec-only primary, full pipeline fallback, PARSeq opt-in | Accuracy + speed | 47 calls, 26 reads, 61.9 s |

### 10.2 Preprocessing

`utils/ocr_utils.py` provides:

- `rectify_plate()` — largest-quadrilateral perspective warp, area-gated, fail-open.
- `enhance_lowlight()` — CLAHE and contrast lift.
- Seven OCR variants: raw, CLAHE colour, sharpened, deskewed, scaled, gamma, bilateral-Otsu.
- Bounded upscaling (`scale = max(2, 200/h)`, cap 800×400, cubic).

### 10.3 Recognition Strategy

The recognition strategy is a gated sequence of cheap-to-expensive operations:

| Step | Operation | Condition | Result |
|---|---|---|---|
| 1 | Plate-likeness gate | Always | Reject non-plate crops; the violation is kept |
| 2 | Two-line test | Always after acceptance | Tall/narrow crops are split into top and bottom halves |
| 3 | Recognition-only PaddleOCR | Accepted crop or each half | One fast text row per line |
| 4 | Line combination | Two-line crops | Best plate-like ordering via `combine_lines()` |
| 5 | Fallback check | Fewer than 8 alphanumerics | Invoke the bounded full Paddle pipeline once |
| 6 | Normalization and confusion fix | Any read | Uppercase, clean, positional character repair |
| 7 | Plate validation | Any normalized read | `confirmed` if plausible with a real state code; otherwise `unreadable` |

The violation record is retained even when OCR returns no usable text; a missing plate never suppresses a confirmed violation.

**Recognition-only fast path.** `paddleocr.TextRecognition` skips the redundant text detector on tight crops and returns a single row quickly. The full `PaddleOCR` pipeline is used only when the rec read has fewer than eight alphanumerics.

**Two-line handling.** `_looks_two_line()` uses aspect ratio (< 2.6) plus layout heuristics. Tall crops go directly to split→recognise-per-row→`combine_lines()`, which tries all concatenation orders for up to three lines and keeps the most plate-like result. This fixes `MP 04 Z` / `R 7493` → `MP04ZR7493`.

**Validation.** `utils/plate_utils.py` defines:

- `STANDARD_RE`: `^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$` (legacy 1–3 letter series).
- `STANDARD2_RE`: `^[A-Z]{2}[0-9]{2}[A-Z]{2}[0-9]{4}$` (modern, ranked highest).
- `BH_RE`: `^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$`.
- `state_code_ok()`: rejects structurally valid but fake state prefixes.
- `is_plausible_plate()`: structural validity **and** real state code.

**Association.** Plates are not chosen by maximum confidence anywhere in a padded crop. `pick_associated_plate()` scores containment in the bike box, vertical position (lower half preferred), confidence, and horizontal centring. This prevents reading a neighbour's plate or a logo.

**Plate-likeness gate.** `plate_likeness()` checks for a bright white/yellow/green region with a dark character fraction, rejecting stickers and watermarks before OCR. Rejected crops never log text or save an image as plate evidence (`--no_plate_gate` restores old behaviour).

**Consensus.** `plate_consensus()` first takes an exact-majority read, then clusters reads within two edits using Levenshtein distance. Each read is weighted by confidence × sharpness × format score, so one sharp frame can rescue blurry neighbours.

**Plate lock.** Once a track has 3+ reads, a plausible plate, and confidence ≥ 0.82, OCR stops for that track. This is the main latency optimisation; `--ocr_every 1` disables it.

### 10.4 OCR Failure Modes and Mitigations

| Failure | Mitigation |
|---|---|
| Tiny/angled plate | Bounded upscale, rectify, 7 variants |
| Two-line plate | Split + order-aware merge |
| Logo/watermark | Plate-likeness gate + bike association |
| Fake state code | `state_code_ok` |
| Confusion (O/0, I/1) | Positional confusion fix |
| Blurry frame | Sharpness-weighted consensus |
| Repeated reads | Per-track throttle + lock |
| Reader hallucination | Length/plausibility gates, PARSeq off |

---

## 11. Night and Adverse-Weather Handling

### 11.1 Preprocessing

`utils/night.py` implements a brightness-gated enhancement:

1. Compute mean V-channel brightness.
2. If below threshold (default 60), apply CLAHE on LAB luminance, gamma 0.75, and bilateral denoise.
3. Optional `dehaze_lite()` adds an unsharp-mask blend for fog/rain.

Modes: `--night auto` (default), `on`, `off`; `--dehaze`; `--night_thresh`. On daytime frames, `auto` is a zero-cost pass-through.

### 11.2 Synthetic Augmentation

`training/augment_night.py` synthesises night, rain, and fog variants with OpenCV only (no albumentations dependency). This supports evaluation and future retraining.

### 11.3 Evaluation

`evaluation/day_night_eval.py` reports bikes, violations, and OCR-confirmed counts for day vs night (real or synthetic) inputs. The current system performs preprocessing only; there is no night-specific retraining yet.

---

## 12. Backend API, Database and Live Hub

### 12.1 Application Startup

`backend/main.py`:

- Creates tables via SQLAlchemy.
- Seeds `admin / admin123` if absent.
- Starts a background warm-up thread for YOLO and OCR (`INFER_WARMUP=0` disables).
- Mounts routers: `violations`, `ops`, `p2`, `infer`.
- Serves `/dashboard/`, `/static`, and `/output` (evidence images).
- Exposes `/health` → `{ok, db, redis}`.

### 12.2 Authentication and Roles

- JWT (HS256), 720-minute expiry.
- bcrypt hashing directly (no passlib, D19).
- Roles: `admin` > `officer` > `viewer`.
- `require(role)` dependency enforces minimum role on writes.

### 12.3 Database Schema

| Table | Purpose |
|---|---|
| `users` | Login and role |
| `cameras` | Camera name, source, location |
| `vehicles` | Mock RTO owner lookup |
| `violations` | Track-aware, model-versioned violation records |
| `challans` | Issued fines and status |
| `watchlist` | Stolen/suspect plates (backend compatibility; UI hidden) |
| `citizen_reports` | Citizen uploads and review state (backend compatibility; UI hidden) |

The violations table is deliberately track-aware (`track_id`) and model-versioned (`model_version`, `confidence`), so switching the tracker or retraining does not require a schema migration.

### 12.4 Key API Endpoints

| Method | Path | Role | Purpose |
|---|---|---|---|
| POST | `/api/auth/login` | public | JWT login |
| POST | `/api/auth/register` | admin | Create user |
| GET/POST | `/api/cameras` | user/admin | List/add cameras |
| POST | `/api/ingest/frame` | officer | Ingest a violation row |
| GET | `/api/violations` | public | Filtered/fuzzy search |
| GET | `/api/violations/{id}` | public | One violation |
| PATCH | `/api/violations/{id}/verify` | officer | Verify/false-positive + plate correction |
| DELETE | `/api/violations/{id}` | officer | Delete row + evidence |
| POST | `/api/challans` | officer | Issue challan (verified only) |
| GET | `/api/challans` | user | List challans |
| PATCH | `/api/challans/{id}` | officer | paid/contested/closed |
| GET | `/api/challans/{id}/pdf` | JWT | Download PDF |
| GET | `/api/analytics/summary` | user | Type/hour/camera/status counts |
| POST | `/api/infer/video` | officer | Upload and process a video |
| POST | `/api/live/publish/{cam}` | officer | Publish a live event |
| GET | `/api/live/status/{cam}` | user | Buffer status |
| WS | `/api/ws/live/{cam}` | public | Live stream |
| POST | `/api/citizen/report` | public | Citizen upload |
| GET/PATCH | `/api/citizen/reports` | user/officer | Review queue |
| GET/POST/DELETE | `/api/watchlist` | user/officer | Watchlist CRUD |
| GET | `/api/watchlist/check` | user | Plate check |
| GET | `/api/reid/trail` | user | Cross-camera plate trail (backend only) |
| GET | `/api/summary/timeline` | user | Violation timeline |
| GET | `/api/i18n` | public | en/hi/gu strings |
| GET | `/api/research/agreement` | user | Agreement by model version |

Camera, citizen, watchlist, ReID, summary, i18n, and research endpoints remain implemented in `ops.py`/`p2.py`; only the five core operational views are exposed in the current dashboard.

### 12.5 Search and Caching

`GET /api/violations` supports `plate`, `type`, `camera`, `since`, `until`, `limit`, `fuzzy`, and `max_dist`. Fuzzy mode fetches up to 500 rows and applies Levenshtein distance in Python, so no PostgreSQL `pg_trgm` extension is needed.

Redis caching is fail-open: if `REDIS_URL` is empty or unreachable, `cache.enabled()` is false and every request hits the database. Search results are cached for 30 seconds and analytics for 60 seconds; ingest, verify, and delete invalidate the relevant prefixes.

### 12.6 Live Hub

`backend/live.py` is an in-process WebSocket hub:

- Per-camera asyncio queues.
- 20-message history replay.
- Drop-full rather than blocking.
- 25-second ping keepalive.
- Publish endpoint for inference workers.

The dashboard connects with `connectLiveWS()` and falls back to 8-second polling; a badge shows `ws: live` or `ws: polling`.

### 12.7 Evidence Storage

Evidence is stored locally under `output/backend_evidence/` through `storage.py`, which exposes an S3-shaped `save_bytes()` API. Paths are stored POSIX-style so the same call site can later target object storage.

### 12.8 Notifications

`backend/notify.py` logs to console and optionally sends Telegram messages using `TELEGRAM_BOT_TOKEN` and `CHAT_ID`. It is fail-open and hooked into verification, challan issuance, and watchlist hits.

### 12.9 PDF Challans

`backend/pdfutil.py` generates a multi-line PDF without reportlab:

- Header and challan/violation IDs.
- Violation type, plate, amount, date, camera, model version.
- Embedded evidence and plate images when available.
- QR placeholder string `CHALLAN:{cid}:V{vid}:{plate}`.

The PDF endpoint accepts the JWT either as a bearer header or as a `?token=` query parameter (for direct browser opening).

### 12.10 Video Upload Inference

`POST /api/infer/video` accepts a video up to 500 MB in `.mp4/.avi/.mov/.mkv/.webm`, writes it to `output/uploads/`, auto-registers the camera, and runs the same pipeline as the CLI.

| Parameter | Default |
|---|---:|
| `camera_id` | 1 |
| `model_version` | `indian-1` |
| `frame_skip` | 2 |
| `max_frames` | 1500 |
| `conf` | 0.35 |
| `ocr_every` | 10 |
| `crop_imgsz` | 640 |
| `dedup` | `true` |
| `defer_logging` | `true` |
| `plate_log_conf` | 0.50 |
| `pending_ocr_every` | 2 |
| `max_snapshots` | 12 |
| `drop_no_plate` | `false` |

The request is synchronous (demo-scale), returns per-type counts, plated/blank row counts, and row IDs, and serves the annotated video under `/output/`. The upload form exposes **log every frame (no dedup)**, **wait for readable plate** (checked by default), and **drop if no plate**. The `dedup` and `defer_logging` flags map directly to the runner; `dedup=false` forces immediate logging. A later shared-runner smoke test returned HTTP 200 in 3.9 s for 6 frames and 1 row with a working annotated video; earlier pre-dedup smoke runs returned larger per-frame row counts.

---

## 13. Officer Dashboard (Frontend)

### 13.1 Design

The dashboard is a static single-page application in `frontend/`:

- Plain HTML, Tailwind CDN, vanilla JavaScript, Chart.js CDN.
- Served by FastAPI at `/dashboard/`.
- No Node/npm build step.
- JWT login gate with `admin / admin123`.
- Dark "command console" theme, mobile bottom navigation, desktop sidebar.

### 13.2 Pages

| Page | Features |
|---|---|
| Live | Latest evidence hero, strip, pause, WebSocket live with polling fallback, video upload with dedup / deferred-plate / drop-unplated controls |
| Violations | Cards, detail modal, verify, mark false positive, correct plate, issue challan, delete frame + evidence |
| Search | Plate, type, date range, fuzzy toggle, keyboard shortcuts |
| Challans | List, PDF download, paid/contested status |
| Analytics | Charts by type, status, and hour; KPI strip |

Camera management, Citizen, and Watchlist/ReID pages were removed from the current frontend because the deployment has no multi-camera or P2 data. The API endpoints remain available for compatibility, and uploads assign camera `1` internally.

### 13.3 UX Details

- Skeleton shimmer instead of spinners.
- Toasts for every mutation.
- Evidence `<img onerror>` fallbacks.
- Plate copy button.
- Keyboard: `/` search, `R` refresh, `Esc` close.
- Live polling paused when the tab is hidden.
- New-violation toast only when the count grows.
- Reduced-motion support.

---

## 14. E-Challan Workflow

The challan lifecycle is a controlled state machine with an explicit human decision between detection and enforcement.

| Current state | Event | Next state | Authority |
|---|---|---|---|
| Detected | Officer approves | Verified | Officer |
| Detected | Officer rejects | False positive | Officer |
| Verified | `POST /api/challans` | Challan issued | Officer |
| Challan issued | Payment recorded | Paid | Officer |
| Challan issued | Driver contests | Contested | Officer |
| Paid | Case closed | Closed | Officer |
| Contested | Case resolved | Closed | Officer |
| False positive | Case archived | Terminal | Officer |

A challan cannot be issued directly from the detected state; the verification gate is enforced by the API.

### 14.1 Fines

| Violation | Fine |
|---|---:|
| No Helmet | ₹1,000 |
| Triple Riding | ₹2,000 |
| Mobile Use | Disabled (was ₹1,500) |

Fines are configurable in `FINES` and overridable per challan.

### 14.2 Verification Gate

`POST /api/challans` returns HTTP 400 unless the violation status is `verified` (D12). This prevents automatic fining on raw detector output and reflects the intended legal workflow: machine assists, human decides.

### 14.3 Notification and PDF

Verification, challan issuance, and watchlist hits trigger fail-open notifications. The challan PDF embeds evidence and a QR placeholder and is downloadable from the Challans page.

---

## 15. Extended Features (P2)

The P2 backend is implemented in `backend/routers/p2.py` with SQLite-friendly tables and no extra dependencies. The current dashboard no longer exposes the Citizen, Watchlist, or ReID screens; these endpoints remain available for future use or API-level demonstration.

| Feature | Endpoint(s) | Description |
|---|---|---|
| Citizen reporting | `POST /api/citizen/report`, `GET/PATCH /api/citizen/reports` | Open photo upload, stored under `output/citizen/`, officer review queue, watchlist auto-check |
| Stolen-vehicle watchlist | `GET/POST/DELETE /api/watchlist`, `GET /api/watchlist/check` | Ingest-time hit triggers notification |
| Cross-camera ReID | `GET /api/reid/trail?plate=` | Plate sightings across cameras over time |
| Video summarisation | `GET /api/summary/timeline` | Condensed violation timeline |
| Multilingual UI | `GET /api/i18n?lang=en\|hi\|gu` | Eight-string UI pack |
| Research metric | `GET /api/research/agreement` | Officer agreement rate vs model version and confidence |

These were chosen because they are demonstrable on a laptop in a five-minute viva without Flutter, hardware, or extra infrastructure.

---

## 16. Testing and End-to-End Verification

### 16.1 Unit Tests

| Suite | Tests | Result |
|---|---:|---|
| `tests/test_box_utils.py` | 7 | 7/7 pass |
| `tests/test_violation_logic.py` | 9 | 9/9 pass |
| `tests/test_plate_utils.py` | 16 | 16/16 pass |
| `tests/test_ocr_night_p2.py` | 8+ | all pass |
| `tests/test_evaluate.py` | 14 | 14/14 pass |
| `tests/test_tracker.py` | 8 | 8/8 pass |
| `tests/test_deferred_logging.py` | 6 | 6/6 pass |
| `tests/test_backend_32.py` | smoke | skips cleanly without backend deps; compiles |

### 16.2 One-Command End-to-End Verifier

`verify_e2e.py` runs:

1. Python dependency check.
2. All seven test files (including evaluation, tracker, and deferred-logging tests).
3. Optional video run through `detect.py` with standard speed settings.
4. CSV schema, row, plate-text leakage, and status checks.
5. Once-per-track dedup check: no repeated `(track_id, violation)` pair.
6. Optional backend boot, `/health`, login, and `/api/violations` smoke.

The completed pre-D36 run on `video-2.mp4` with `--backend` passed **15/15 checks green**. The current tests-only mode passes **8/8** records (dependency check plus seven suites). A post-D36 full `frame_skip=1` rerun was interrupted by a local CUDA/OCR process hang in this environment; the D36 evidence below is therefore a shorter `frame_skip=4` smoke, not a replacement for the D35 full-clip baseline. The verifier now deletes stale CSV/profile/video outputs before each video run so appended old rows cannot create false dedup failures.

### 16.3 Upload Smoke Test

`POST /api/infer/video` through the shared runner returned:

| Metric | Value |
|---|---|
| HTTP status | 200 |
| Frames processed | 42 |
| Time | 6.3 s |
| Violation rows | 1 |
| Dedup | `false` (per-frame diagnostic) |
| Annotated video | Served under `/output/` |
| `/api/violations` | OK |

Smoke rows and artifacts were removed after the test. A second 6-frame smoke with the default dedup path returned 1 row in 3.9 s.

### 16.4 Static Analysis

All changed Python files pass `py_compile`; the full backend package compiles cleanly. JavaScript is not executed in the sandbox (no Node), so browser verification is done against the running server.

---

## 17. Quantitative Evaluation and Results

### 17.1 Model Accuracy

Five in-scope classes: **mAP@0.5 = 0.880**. See Section 8.4 for the per-class table.

### 17.2 Clip-Level Evaluation (D34)

The evaluation harness scores a `detect.py` CSV and `profile.json` against a ground-truth JSON. The D34 table below is retained as the **pre-dedup baseline**; Section 17.6 reports the current ByteTrack + dedup pipeline.

**Ground truth for `video-2.mp4`** (manually seeded):

| Plate | Violations |
|---|---|
| MP04ZR7493 | No Helmet |
| MP04YK0621 | No Helmet |
| MP04YF6128 | No Helmet |

**Results:**

| Metric | Value |
|---|---|
| Rows used (confirmed) | 919 |
| Ground-truth plates | 3 |
| Exact matches | **3/3 (100%)** |
| Mean CER (matched) | **0.000** |
| Plate precision / recall / F1 | **0.375 / 1.000 / 0.545** |
| Violation micro P/R/F1 (No Helmet) | **0.375 / 1.000 / 0.545** |
| Elapsed | **146.8 s** |
| Throughput | **3.19 fps** |
| OCR reads | 42 |
| OCR time | 52.9 s |
| Per OCR read | 1260 ms |
| Paddle calls / PARSeq calls | 143 / 0 |

**Spurious confirmed plates** (counted as false positives because the seed GT lists only three bikes):

| Plate | Rows | Mean confidence |
|---|---:|---:|
| MP04ZF9619 | 66 | 0.86 |
| MF04TK0621 | 40 | 0.80 |
| EP55TF6128 | 20 | 0.73 |
| MP04ZO1027 | 6 | 0.93 |
| RA23O1027 | 4 | 0.54 |

These are not necessarily wrong reads; they are other bikes in the clip that are not yet annotated in the ground truth. The low precision therefore reflects **incomplete annotation**, not necessarily OCR error. This is stated explicitly in the evaluation output and decision log.

### 17.3 Latency Breakdown

| Stage | Time |
|---|---:|
| `detect_all` (full-frame YOLO) | 15.4 s |
| `process` (crops + OCR) | 72.6 s |
| Video write | 17.6 s |
| Other | 41.1 s |
| **Total** | **146.8 s** |

### 17.4 Speed Optimisation History

| Milestone | Clip | Time | Notes |
|---|---|---:|---|
| D30: throttle + batched PARSeq + warmup | 6 s clip | 245 s → 195 s | First speed pass |
| D31: throttle all OCR + skip large-bike crop + profiler | 6 s clip | further reduction | Profiling enabled |
| D32: two-line rescue | 468-frame `video-2.mp4` | 592 s | Accuracy fix, PARSeq disabled |
| **D33: rec-only fast path + plate lock** | **468-frame `video-2.mp4`** | **146.8 s** | **3.19 fps** |
| E2E video run | `video-2.mp4` | 149.4 s | Verification run |

The optimisation reduced runtime on the same 468-frame clip from 592.0 s to 146.8 s, a factor of approximately four, while preserving the target plate `MP04ZR7493`. The remaining cost is dominated by per-crop processing and OCR rather than full-frame detection.

### 17.5 Demo Video Observations

An earlier demo video (`input-video.mp4`) produced 116 violation rows:

| Category | Rows |
|---|---:|
| No Helmet only | 75 |
| No Helmet + Triple Riding | 40 |
| Triple Riding only | 1 |
| Rows with plate text | 14 |

The duplicate-row count motivated the tracker, OCR throttle, eval harness, and eventually D35. The current pipeline now logs once per tracked bike/violation by default; `--no_dedup` and the upload checkbox restore per-frame rows when raw counts are needed.

### 17.6 Current Tracking and Dedup Results (D35)

This subsection supersedes the per-frame row counts in Sections 17.2–17.5 for the current pipeline. All runs use the shared runner (`detection/runner.py`), ByteTrack (`--tracker bytetrack`), and dedup enabled unless stated otherwise.

**Full clip — `video-2.mp4` (468 frames, no annotated-video write):**

| Metric | Value |
|---|---|
| Tracks seen | 18 |
| Tracks with logged violations | 13 |
| Emitted rows | 13 |
| Duplicate `(track, violation)` rows | **0** |
| Total time | **122.7 s** |
| Throughput | **3.8 fps** |
| `detect_all` time | 14.2 s |
| Crop/process time | 81.2 s |
| OCR calls / successful reads | 47 / 26 |
| OCR time | 61.9 s |
| Paddle / PARSeq calls | 167 / 0 |

The 13 rows contained 6 readable plates and 7 blank plates. Blank plates are tracks where OCR never produced a plausible read; they are still valid violation rows. Because annotated-video writing was disabled, the 122.7 s figure is not directly comparable with the 146.8 s D33 run, which included video write.

**Multi-bike diagnostic clip (120 frames):**

| Mode | Rows | Tracks | Duplicate rows |
|---|---:|---:|---:|
| `--no_dedup` | 365 | 7 | 358 |
| default dedup | **7** | **7** | **0** |

Later OCR reads patched four of the seven emitted rows with usable plates (`MP04ZR7493`, `MP04YK0621`, `MP04ZO1527`, `MP04ZF9619`), demonstrating the late-read plate-update path.

**Per-track evaluation — `video-2.mp4`:**

A 13-track ground-truth template was generated with `evaluate.py --init-gt --tracks` and scored with `--group-by track`:

| Metric | Value |
|---|---|
| Ground-truth tracks | 13 |
| Ground-truth plates | 6 |
| Tracks matched by ID | **13/13** |
| Plate exact matches | **6/13** |
| Violation micro P/R/F1 | **1.00 / 1.00 / 1.00** |
| Duplicate rows | **0** |
| Latency | 122.7 s (3.82 fps, 1317 ms/read) |

The 6/13 plate score is dominated by the seven tracks with no readable plate; it is not evidence that OCR misread six different plates. The track template is generated automatically and must be manually reviewed before being cited as verified ground truth. Outputs are stored under `evaluation/outputs/eval_video-2_tracks.json` and `.md`.

### 17.7 Deferred Plate-Gated Logging (D36)

The D35 pipeline logs the first violating frame immediately and patches the plate later if OCR improves. That works, but the initial row can still be blank even when a readable plate appears a few frames later, and the saved evidence is not necessarily the frame nearest the best plate read. D36 changes the default to **deferred, plate-gated logging**:

1. Each violating frame is stored as a lightweight per-track snapshot (bike crop, counts, violation types, plate crop), bounded by `--max_snapshots` (default 12). One anchor snapshot per violation type prevents a long wait from evicting all proof frames.
2. No row is written while the track has no plausible plate at or above `--plate_log_conf`.
3. When a plate is accepted, each pending violation type selects the violating snapshot **nearest to the plate-read frame**. Types sharing a frame share one row; types on different frames produce one row each.
4. Pending tracks get an OCR cadence of `--pending_ocr_every` (default 2) instead of `--ocr_every` (default 10), improving plate acquisition on short passes.
5. At track retirement or end-of-video, remaining pending violations are flushed as blank-plate rows by default. `--drop_no_plate` drops them instead, and `--no_dedup` forces immediate per-frame logging for diagnostics.
6. ByteTrack fallback IDs were moved into a negative namespace and retired states are briefly tombstoned, so a revived ByteTrack ID reuses its logged/pending state rather than creating a duplicate track object.

**Deferred smoke — `video-2.mp4`, `--frame_skip 4`:**

| Metric | Value |
|---|---:|
| Source frames / processed | 468 / 117 |
| Tracks seen | 18 |
| Emitted rows | 11 |
| Rows with accepted plate | **6** |
| Blank rows flushed at track end | 5 |
| Duplicate `(track, violation)` rows | **0** |
| Total time | 92.8 s |
| Throughput | 1.3 fps |

The 5 blank rows are tracks where OCR never produced a plausible plate; they are explicit, auditable blanks rather than silently discarded events. This run is not directly comparable to the D35 full-clip result because it processes every fourth frame.

**Immediate vs deferred on `test-video.mp4` (`--frame_skip 3`):**

| Mode | Rows | Plated | Blank |
|---|---:|---:|---:|
| Deferred (default) | 2 | 0 | 2 |
| Immediate (`--no_dedup`) | 12 | 0 | 12 |

The deferred run collapses repeated frames into one row per track/type and waits for a plate; when no plausible plate appears, it flushes the blank row at track end. The immediate run remains available for raw per-frame diagnostics.

---

## 18. Discussion

### 18.1 What Worked

- **Direct evidence classes** removed the fragile face-count heuristics and the giant-face-box noise.
- **Single model** simplified deployment and reduced inference passes.
- **Full-frame → crop merge** made detection robust to imperfect bike boxes.
- **Recognition-only OCR** produced the largest single speed win while improving accuracy on tight plate lines.
- **Plate association and gating** eliminated the "logo read as plate" class of errors.
- **Two-line handling** solved a genuinely Indian failure mode (`MP 04 Z` / `R 7493`).
- **Verified-only challans** make the system ethically and legally defensible.
- **ByteTrack plus dedup** converts dozens of repeated per-frame detections into one auditable row per tracked bike, while late OCR reads still improve the stored plate.
- **Deferred plate-gated logging** separates detection from emission: a violation is held until the plate is readable, then the nearest violating frame becomes the evidence, so the stored row and its plate belong to the same moment. Explicit blank fallback keeps unplated events auditable.

### 18.2 Accuracy vs Speed Trade-off

The project deliberately favours a precision-first plate path and a recall-first detection path:

- Detection thresholds are low, then filtered by geometry, cross-class NMS, rider-region checks, and temporal smoothing.
- OCR is gated hard before it runs, then optimised aggressively once it does.
- The plate lock trades the chance of a sharper later read for a ~4× runtime reduction; the threshold is tunable.

### 18.3 Evaluation Caveat

The clip-level precision is limited by ground-truth completeness. Exact-match rate and CER are the more reliable indicators at this stage; precision should be re-cited after annotating every bike in the clip. The 13-track template used for the D35 per-track score is generated automatically and still needs manual review, especially for the seven tracks with no readable plate. This is an honest limitation, not a hidden one.

### 18.4 Engineering Quality

The project maintains:

- A 36-entry decision log explaining non-obvious choices.
- A chronological changelog.
- A single-source-of-truth pipeline document.
- A command catalogue.
- A one-command verifier.
- A clip-level evaluation harness with per-track and dedup metrics.
- Dedicated tracker and evaluation test suites.

This documentation discipline is itself a deliverable and makes the system defensible in a viva.

---

## 19. Limitations

1. **ByteTrack can still switch or merge IDs** in dense, occluded traffic; there is no appearance-based ReID to recover a broken track.
2. **Dedup hides repeated events by design.** One row is emitted per `(track_id, violation)`; per-frame counts require `--no_dedup` or the upload toggle.
3. **Deferred logging still needs a readable plate.** If OCR never accepts one, the default flush writes an explicit blank row (or drops it with `--drop_no_plate`); late-read patching only helps while the track is alive.
4. **Deferred logging trades memory and OCR work for better evidence.** Up to `--max_snapshots` crops per track are retained, and pending tracks run OCR more often; this is bounded but adds cost on long, crowded clips.
5. **Triple riding depends on a single-frame detector** plus a head-count gate; temporal K-of-N confirmation is future work.
6. **Plate lock stops further OCR** after a confident consensus, so a sharper frame arriving after lock is ignored.
7. **Daytime-biased training data.** Night mode is preprocessing only; no night-specific retraining.
8. **Mobile-phone use is out of scope** (rare class, AP 0.420).
9. **The dashboard is single-camera.** Camera management, Citizen, Watchlist, and ReID screens were removed from the frontend; their backend endpoints remain but are not part of the current demo flow.
10. **Single-host demo topology.** The live hub is in-process and assumes one worker; multi-camera HLS and horizontal scaling are future work.
11. **Dashboard CDN dependency.** Tailwind and Chart.js load from CDNs, so a fully offline demo needs local assets.
12. **Upload inference is synchronous.** Long clips block the request; `frame_skip` and `max_frames` bound the work.
13. **Ground-truth coverage is incomplete.** The 13-track template is auto-generated and still needs manual review; non-violating tracks are not exported.
14. **No edge/TensorRT deployment yet.**

---

## 20. Future Work

### 20.1 Short Term

1. **Tracker tuning and ReID** for dense traffic, including ID-switch detection and appearance-based recovery.
2. **K-of-N temporal confirmation** for triple riding and no-helmet.
3. **Complete clip annotations** and manual review of per-track ground truth for honest precision/recall.
4. **Local dashboard assets** for fully offline demos.
5. **Async upload jobs** with progress polling instead of a synchronous request.

### 20.2 Medium Term

6. **Night-time dataset collection and retraining** (500–1,000 frames).
7. **Vertical plate-box expansion** when the detector covers only one row of a two-line plate.
8. **Active learning loop** using officer corrections and false-positive labels.
9. **Additional violations**: seatbelt, signal jump, wrong-way, overspeeding (with calibration).
10. **Hotspot maps** with Leaflet/OpenStreetMap.

### 20.3 Long Term

11. **Edge deployment**: ONNX → TensorRT/OpenVINO → FP16/INT8 on Jetson or Raspberry Pi.
12. **Multi-camera ingest**: RTSP/HLS, frame queue (Redis/Kafka), horizontal workers.
13. **Object storage** (S3/MinIO) for evidence at scale.
14. **Citizen PWA** with challan lookup and payment.
15. **Research output**: ablation of ADown, C2f-FasterNet, and LSCD, plus edge benchmarks.

---

## 21. Conclusion

The project delivers a complete, working traffic-enforcement pipeline rather than an isolated detector. Starting from a fragile dual-model prototype, it converges on one enhanced YOLOv8 model with direct violation evidence, a robust per-bike pipeline, a fast and accurate Indian plate reader, a real FastAPI service layer, and a professional officer dashboard with a verified-only e-challan workflow.

The measured results support the design: **0.880 mean mAP@0.5** on the five in-scope classes, **3/3 exact plate reads at CER 0.000** on the original evaluation clip, a **pre-D36 full E2E at 15/15 checks green**, and a **4× runtime reduction** (592 s → 146.8 s) from the recognition-only OCR fast path and per-track plate lock. The ByteTrack + dedup runner produced **13 rows across 18 tracks with zero duplicate `(track, violation)` rows** in **122.7 s / 3.8 fps** on the 468-frame clip without annotated-video writing. The newer deferred plate-gated mode produced **11 rows (6 plated, 5 explicit blanks) with zero duplicates** on a 117-processed-frame smoke, and the test-only verifier now passes **8/8**. The remaining gaps — tracker ID switches, night retraining, complete ground truth, deferred-mode parameter calibration, and edge deployment — are explicitly scoped and supported by an architecture that is ready to receive them.

The system is demonstrable end-to-end on a laptop, documented decision-by-decision, and structured so that each layer can be improved independently. It is a suitable final-year engineering contribution: technically deep, measurably evaluated, and practically deployable.

---

## 22. References

1. J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," *CVPR*, 2016.
2. G. Jocher et al., "Ultralytics YOLOv8," Ultralytics, 2023.
3. J. Chen et al., "FasterNet: Towards Faster and More Efficient Neural Networks," *CVPR*, 2023.
4. Y. Wang, H. Li, and X. Chen, "ADown: Efficient Downsampling for Small Object Detection," in *ISoIRS*, 2025 (as cited by the project architecture notes).
5. Y. Du et al., "PP-OCR: A Practical Ultra Lightweight OCR System," *arXiv*, 2020.
6. PaddleOCR contributors, "PaddleOCR: Awesome Multilingual OCR Toolkits," 2020–2025.
7. D. Bautista and R. Atienza, "Scene Text Recognition with Permuted Autoregressive Sequence Models (PARSeq)," *ECCV*, 2022.
8. N. Wojke, A. Bewley, and D. Paulus, "Simple Online and Realtime Tracking with a Deep Association Metric (DeepSORT)," *ICIP*, 2017.
9. Y. Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box," *ECCV*, 2022.
10. J. Cao et al., "OC-SORT: Observation-Centric SORT," *CVPR*, 2023.
11. S. Tiangolo, "FastAPI: Modern, Fast Web Framework for Building APIs with Python," 2018–2025.
12. SQLAlchemy authors, "SQLAlchemy Documentation," 2006–2025.
13. Roboflow Universe, "violation-detection-by-bikes-5ifod," dataset v1, CC BY 4.0.
14. Ministry of Road Transport and Highways, Government of India, "Motor Vehicles Act — Penalties for Helmet and Triple Riding Violations," current amendment.
15. A. Bewley et al., "Simple Online and Realtime Tracking (SORT)," *ICIP*, 2016.
16. M. Jaderberg et al., "Reading Text in the Wild with Convolutional Neural Networks," *IJCV*, 2016.
17. R. Smith, "An Overview of the Tesseract OCR Engine," *ICDAR*, 2007 (background comparison).
18. OpenCV contributors, "OpenCV: Open Source Computer Vision Library," 2000–2025.
19. PyTorch contributors, "PyTorch: An Imperative Style, High-Performance Deep Learning Library," *NeurIPS*, 2019.
20. Project repository, internal documents: `flow.md`, `decisions.md`, `changelog.md`, `ROADMAP.md`, `premidfyp.md`, `ocr.md`.

---

## Appendix A — Project Structure

```text
finalyear/
├── detect.py                     # video/webcam entry point
├── test_image.py                 # single-image entry point
├── debug_test.py                 # raw detection dump
├── check_models.py               # model info
├── evaluate.py                   # clip-level evaluation harness (D34)
├── verify_e2e.py                 # one-command end-to-end verifier
├── requirements.txt              # full environment
├── backend/
│   ├── main.py                   # FastAPI app + startup + static mounts
│   ├── config.py                 # env-driven configuration
│   ├── database.py               # SQLAlchemy engine/session
│   ├── models.py                 # ORM entities
│   ├── schemas.py                # Pydantic schemas
│   ├── auth.py                   # JWT + bcrypt + RBAC
│   ├── cache.py                  # fail-open Redis helper
│   ├── storage.py                # local evidence store (S3-shaped API)
│   ├── dblogger.py               # DB + CSV logger
│   ├── live.py                   # in-process WebSocket hub
│   ├── notify.py                 # console + Telegram notifications
│   ├── pdfutil.py                # challan PDF + fuzzy match
│   ├── infer.py                  # upload inference service
│   ├── requirements.txt          # backend-only dependencies
│   └── routers/
│       ├── violations.py         # ingest/search/verify/delete
│       ├── ops.py                # auth/cameras/challans/live/analytics/PDF
│       ├── p2.py                 # citizen/watchlist/ReID/i18n/research
│       └── infer.py              # POST /api/infer/video
├── detection/
│   ├── model_inference.py        # YOLO wrapper, class sets, NMS, merge
│   ├── motorcycle_pipeline.py    # per-bike orchestration
│   ├── runner.py                 # shared CLI/backend frame loop + dedup
│   ├── tracker.py                # ByteTrack adapter, BikeTrack, IoU fallback
│   ├── orphans.py                # synthetic orphan-bike recovery
│   └── violation_logic.py        # pure violation rules
├── utils/
│   ├── box_utils.py              # IoU, pad, translate
│   ├── ocr_utils.py              # OCR engines, variants, gating, two-line
│   ├── plate_utils.py            # validation, geometry, consensus
│   ├── night.py                  # brightness gate, CLAHE, dehaze
│   ├── logger.py                 # CSV evidence logger
│   └── draw_utils.py             # boxes, banners, colours
├── frontend/
│   ├── index.html                # static SPA
│   ├── app.js                    # API/WS client and views
│   └── styles.css                # theme and components
├── training/
│   ├── train_indian_model.py     # training entry
│   ├── evaluate_models.py        # mAP evaluation
│   ├── augment_night.py          # synthetic night/rain/fog
│   ├── arch/
│   │   ├── enhanced_indian.yaml  # nc=6 architecture
│   │   └── custom_modules.py     # PConv, C2f_FasterNet, LSCD, ADown
│   └── runs/detect/indian-model-2v640/best.pt
├── evaluation/
│   ├── confusion_matrix_models.py
│   ├── confusion_matrix_violations.py
│   ├── create_ground_template.py
│   ├── day_night_eval.py
│   ├── ocr_eval.py
│   ├── ground_truth.json         # verified 3-plate clip ground truth
│   ├── ground_truth_tracks.json  # generated 13-track template (review needed)
│   └── outputs/                  # eval_video-2.json/.md + track eval outputs
├── tests/
│   ├── test_box_utils.py
│   ├── test_violation_logic.py
│   ├── test_plate_utils.py
│   ├── test_ocr_night_p2.py
│   ├── test_evaluate.py
│   ├── test_tracker.py
│   ├── test_deferred_logging.py
│   └── test_backend_32.py
├── datasets/
│   └── indian_traffic/           # data.yaml, train/valid/test
├── output/                       # evidence, CSVs, annotated videos, profiles
├── ROADMAP.md
├── flow.md
├── decisions.md
├── changelog.md
├── commands.txt
├── premidfyp.md
├── ocr.md
├── .env.example
└── violations.db
```

---

## Appendix B — Setup and Reproduction Commands

### B.1 Environment

```bash
# From the repository root (Windows PowerShell / WSL)
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt

# Optional GPU torch first (example CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### B.2 Train

```bash
cd training
python train_indian_model.py \
  --data ../datasets/indian_traffic/data.yaml \
  --epochs 80 --imgsz 640 --batch 16 --patience 30 \
  --name indian-model-2v640
```

### B.3 Evaluate the Model

```bash
python training/evaluate_models.py \
  --model training/runs/detect/indian-model-2v640/best.pt \
  --data datasets/indian_traffic/data.yaml \
  --exclude-mobile
```

### B.4 Run Inference

```bash
MODEL=training/runs/detect/indian-model-2v640/best.pt

# Single image
python test_image.py --model $MODEL --image image1.jpg --show

# Video (speed settings, default ByteTrack + once-per-track dedup)
python detect.py --model $MODEL --source video-2.mp4 \
  --frame_skip 1 --ocr_every 10 --crop_imgsz 640 --profile

# Raw per-frame rows for diagnostics
python detect.py --model $MODEL --source video-2.mp4 \
  --frame_skip 1 --ocr_every 10 --crop_imgsz 640 --no_dedup

# IoU fallback tracker (no lap dependency)
python detect.py --model $MODEL --source video-2.mp4 --tracker iou

# Webcam
python detect.py --model $MODEL --source 0 --show --no_save_video

# Log into the database
python detect.py --model $MODEL --source video-2.mp4 \
  --use_db --camera_id 1 --model_version indian-1

# Night mode
python detect.py --model $MODEL --source video-2.mp4 --night auto --dehaze

# Debug raw boxes
python debug_test.py --model $MODEL --image image1.jpg --conf 0.01
```

### B.5 Run the Backend and Dashboard

```bash
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000

# Dashboard: http://127.0.0.1:8000/dashboard/
# API docs:  http://127.0.0.1:8000/docs
# Health:    http://127.0.0.1:8000/health
# Login:     admin / admin123
```

### B.6 Run Tests and E2E

```bash
# Unit tests
python tests/test_box_utils.py
python tests/test_violation_logic.py
python tests/test_plate_utils.py
python tests/test_ocr_night_p2.py
python tests/test_evaluate.py
python tests/test_tracker.py
python tests/test_deferred_logging.py

# Full E2E (video + CSV + dedup checks)
python verify_e2e.py --video video-2.mp4

# E2E with backend smoke
python verify_e2e.py --video video-2.mp4 --backend
```

### B.7 Clip-Level Evaluation

```bash
# Score an existing run against the generated track template
python evaluate.py \
  --csv output/eval_tracks_run2/violations_log.csv \
  --gt evaluation/ground_truth_tracks.json \
  --group-by track \
  --out evaluation/outputs/eval_video-2_tracks

# Score the verified 3-plate plate-level ground truth
python evaluate.py \
  --csv output/eval_tracks_run2/violations_log.csv \
  --gt evaluation/ground_truth.json \
  --group-by plate \
  --out evaluation/outputs/eval_video-2

# Run detect.py first, then score
python evaluate.py --run --video video-2.mp4 \
  --gt evaluation/ground_truth_tracks.json --group-by track

# Generate a per-track ground-truth template (manual review required)
python evaluate.py --init-gt --tracks \
  --from-csv output/eval_tracks_run2/violations_log.csv \
  --video video-2.mp4 --out evaluation/ground_truth_tracks.json
```

### B.8 Optional Native PostgreSQL / Redis

```bash
# Install natively (no Docker), then set in .env:
# DATABASE_URL=postgresql+psycopg://traffic:traffic@localhost:5432/traffic
# REDIS_URL=redis://localhost:6379/0
# CACHE_TTL_S=30
```

---

## Appendix C — Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./violations.db` | Database connection |
| `JWT_SECRET` | `dev-secret-change-me` | JWT signing key |
| `JWT_EXPIRE_MIN` | `720` | Token lifetime (minutes) |
| `EVIDENCE_DIR` | `./output/backend_evidence` | Evidence storage directory |
| `REDIS_URL` | empty | Enables Redis cache when set |
| `CACHE_TTL_S` | `30` | Search cache TTL (seconds) |
| `INFER_WARMUP` | `1` | Set `0` to disable startup warm-up |
| `OCR_ENABLE_PARSEQ` | `0` (off) | Opt-in PARSeq engine |
| `OCR_DISABLE_PARSEQ` | unset | Fast mode when set |
| `PARSEQ_MAX_VARIANTS` | `3` | Max variants for PARSeq |
| `TELEGRAM_BOT_TOKEN` | empty | Telegram notifications |
| `CHAT_ID` | empty | Telegram chat destination |

---

## Appendix D — API Reference

### D.1 Authentication

```http
POST /api/auth/login
Content-Type: application/x-www-form-urlencoded

username=admin&password=admin123
```

Response:

```json
{"access_token": "<jwt>", "token_type": "bearer"}
```

All protected calls use `Authorization: Bearer <jwt>`.

### D.2 Example: Ingest a Violation

```http
POST /api/ingest/frame
Authorization: Bearer <officer-jwt>
Content-Type: application/json

{
  "camera_id": 1,
  "track_id": 7,
  "violation_type": "No Helmet",
  "plate_text": "MP04ZR7493",
  "helmet_count": 0,
  "valid_helmet_count": 0,
  "unhelmeted_count": 1,
  "confidence": 0.91,
  "model_version": "indian-1",
  "evidence_image": "output/backend_evidence/xxx_violation.jpg",
  "plate_image": "output/backend_evidence/xxx_plate.jpg"
}
```

### D.3 Example: Verify and Issue a Challan

```http
PATCH /api/violations/42/verify
Authorization: Bearer <officer-jwt>
Content-Type: application/json

{"status": "verified", "plate_text": "MP04ZR7493"}
```

```http
POST /api/challans
Authorization: Bearer <officer-jwt>
Content-Type: application/json

{"violation_id": 42, "amount": 1000}
```

### D.4 Example: Upload a Video

```http
POST /api/infer/video
Authorization: Bearer <officer-jwt>
Content-Type: multipart/form-data

file=<video>
camera_id=1
frame_skip=2
max_frames=1500
ocr_every=10
crop_imgsz=640
```

Response:

```json
{
  "camera_id": 1,
  "model_version": "indian-1",
  "frames_processed": 240,
  "bikes_seen": 18,
  "violation_rows": 50,
  "by_type": {"No Helmet": 50},
  "violations": [{"id": 1045, "frame": 12, "violations": ["No Helmet"], "plate": "MP04ZR7493"}],
  "annotated_video": "output/upload_20261202_120000_cam1.mp4",
  "annotated_url": "/output/upload_20261202_120000_cam1.mp4",
  "elapsed_s": 11.4
}
```

### D.5 Example: Fuzzy Search

```http
GET /api/violations?plate=MP04ZR7493&fuzzy=true&max_dist=2
```

### D.6 Example: WebSocket

```javascript
const ws = new WebSocket(`ws://${location.host}/api/ws/live/1`);
ws.onmessage = (e) => console.log(JSON.parse(e.data));
```

---

## Appendix E — Decision Log (D01–D36)

| ID | Decision | Rationale |
|---|---|---|
| D01 | No Docker; native services | Team/Colab/laptop constraints; SQLite + opt-in Postgres/Redis |
| D02 | Backend before tracking | Unblock API/dashboard; track-aware schema avoids migration |
| D03 | SQLite default, Postgres-ready | Zero setup; one env var scales |
| D04 | Local evidence, S3-shaped API | Same call site for future object storage |
| D05 | Triple total = valid + unhelmeted | Avoid double-counting one rider |
| D06 | Clean frame vs annotated canvas | Prevent detection feedback loops |
| D07 | Rider fallback gated by bike size | Distant bikes were auto-violating |
| D08 | Helmet position filter relaxed | Close-up helmets were rejected |
| D09 | OCR length gate | Killed EasyOCR hallucinations |
| D10 | Low face thresholds + geometric filters | Giant face boxes broke counting |
| D11 | Bounded OCR upscale | Avoid 10× blow-ups |
| D12 | Challan requires verification | No auto-fining on raw output |
| D13 | Split ML/backend requirements | Avoid dependency conflicts |
| D14 | CSV retained alongside DB | Offline analysis + viva fallback |
| D15 | Model-versioned records | Retrain without schema changes |
| D16 | Redis is search-cache only, fail-open | Never breaks SQLite-only runs |
| D17 | Static SPA, no React build | No Node toolchain; portable later |
| D18 | Dashboard UX details | Professional, mobile-friendly demo |
| D19 | bcrypt direct, no passlib | passlib broken against bcrypt 4 |
| D20 | Single Indian model replaces dual pipeline | Direct evidence, fewer noise sources |
| D21 | Typo tolerance in labels and code | Re-exports cannot break pipeline |
| D22 | OCR rectify + 7 variants + confusion fix | Angled/night plates |
| D23 | Gated night enhance, cv2-only synth | Laptop-safe, no new deps |
| D24 | In-process live hub + WS + publish | Real-time dashboard without Redis pubsub |
| D25 | Real PDF + notify + fuzzy search | Demo-grade completeness |
| D26 | P2-lite features | High impact, low infra |
| D27 | Mobile use out of scope | Rare class; saves a forward pass |
| D28 | Video-recall fix batch | 832 inference, merge, cross-class NMS |
| D29 | Plate association + gate + consensus + CSV schema | Precision-first plate path |
| D30 | OCR throttle + batched PARSeq + warmup | First speed pass |
| D31 | Throttle all OCR + skip large-bike crop + profiler | Second speed pass |
| D32 | Two-line plate merge + split rescue | Indian two-row plates |
| D33 | Rec-only OCR + bounded fallback + plate lock | 592 s → 146.8 s |
| D34 | Clip-level evaluation harness | Turn demo into measurable numbers |
| D35 | Shared runner + ByteTrack + once-per-track dedup | Persistent IDs, one row per bike/violation, late-read plate patching; removes CLI/backend duplication |
| D36 | Deferred plate-gated logging | Hold violating snapshots until a plausible plate is accepted, emit the nearest violating frame, explicit blank fallback or `--drop_no_plate`; negative fallback IDs + retired-state tombstones prevent duplicate tracks |

---

## Appendix F — Abbreviations and Glossary

| Term | Meaning |
|---|---|
| ANPR | Automatic Number-Plate Recognition |
| AP | Average Precision |
| CER | Character Error Rate |
| CLAHE | Contrast-Limited Adaptive Histogram Equalization |
| CRNN | Convolutional Recurrent Neural Network |
| FPN | Feature Pyramid Network |
| IoU | Intersection over Union |
| JWT | JSON Web Token |
| K-of-N | Confirmation rule requiring K detections in N frames |
| mAP | Mean Average Precision |
| NMS | Non-Maximum Suppression |
| OCR | Optical Character Recognition |
| PANet | Path Aggregation Network |
| PARSeq | Permuted Autoregressive Sequence model |
| RBAC | Role-Based Access Control |
| ReID | Re-identification |
| RTSP | Real Time Streaming Protocol |
| SPA | Single-Page Application |
| SPPF | Spatial Pyramid Pooling — Fast |
| YOLO | You Only Look Once |

---

*End of report.*
