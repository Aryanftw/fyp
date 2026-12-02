# Traffic Violation Detection System

## Phase II Development Roadmap: From Prototype to Deployable Smart-City System

### Executive Overview

The current Phase-I implementation establishes a computer-vision-based traffic violation detection pipeline using dual enhanced-YOLOv8 models, EasyOCR, and CSV-based logging. Phase II focuses on transforming this prototype into a complete, scalable, and deployable smart-city traffic enforcement system.

The proposed Phase-II system addresses the principal limitations identified in Phase I, including poor performance under night-time conditions, OCR failures on small or angled license plates, rider-counting errors caused by occlusion and camera orientation, duplicate violation records caused by the absence of object tracking, limited violation coverage, and the lack of a persistent backend, dashboard, multi-camera support, and edge deployment.

The development strategy is divided into three priority levels:

* **P0 — Core system capabilities:** Essential for transforming the existing pipeline into a complete application.
* **P1 — Differentiating capabilities:** Features intended to significantly improve technical depth and demonstrate research and engineering contributions.
* **P2 — Advanced extensions:** High-impact features to be implemented only if sufficient development time remains.

The recommended approach is to complete all P0 components first, select approximately three P1 features, and reserve P2 features for the final development buffer.

---

# 1. Phase-I Baseline

## 1.1 Current Architecture

The existing Phase-I system follows the pipeline below:

```text
Video / Webcam
      │
      ▼
Motorcycle Detection
(Full-frame detection, NMS IoU = 0.45)
      │
      ▼
Pad + Crop
(12% padding per detected motorcycle)
      │
      ├── Helmet Detection
      ├── License Plate Detection
      └── Face Detection
              │
              ▼
Post-processing
• Helmet NMS (IoU = 0.30)
• Face filtering
• Position filtering
  - Upper 65% of motorcycle crop
  - Size constraints
              │
              ▼
Violation Analysis
• Head–helmet overlap > 0.60 → No Helmet
• Rider count > 2 → Triple Riding
              │
              ▼
If Violation Detected
• License plate crop
• Five-variant preprocessing
• EasyOCR
              │
              ▼
CSV Log + JPEG Evidence
```

The Phase-I implementation uses enhanced YOLOv8-based models. The helmet detection model achieves **mAP@0.5 = 0.798 at approximately 2.6 ms inference time**, while the motorcyclist detection model achieves **mAP@0.5 = 0.877 at approximately 2.8 ms inference time**. The architecture incorporates YOLOv8n with ADown, C2f-FasterNet, and LSCD-Head modifications.

## 1.2 Identified Limitations

The following limitations have been identified in the Phase-I system:

1. Reduced detection performance under night-time conditions.
2. OCR failures involving small, low-resolution, or angled license plates.
3. Under-counting of riders when faces are not clearly visible.
4. Reduced detection accuracy under significant occlusion.
5. Absence of object tracking, resulting in duplicate violation records.
6. Support for only two violation categories.
7. CSV-only data storage.
8. Absence of a backend API and persistent database.
9. Absence of a web-based monitoring dashboard.
10. No multi-camera architecture.
11. No dedicated edge-deployment capability.

Phase II is therefore intended to address these limitations while establishing a complete end-to-end traffic monitoring platform.

---

# 2. Target System Architecture

The proposed Phase-II architecture consists of five major layers: ingestion, AI inference, backend services, evidence storage, and user-facing applications.

```text
┌──────────────────────────────────────────────────────────────┐
│                     INGESTION LAYER                          │
│                                                              │
│ CCTV / RTSP / IP Cameras | Webcam | Video Upload            │
│ Citizen Mobile Upload → FFmpeg → HLS Frames                 │
└──────────────────────────────┬───────────────────────────────┘
                               │
                         Frame Queue
                      Redis / Kafka
                               │
┌──────────────────────────────▼───────────────────────────────┐
│                  AI INFERENCE SERVICE                         │
│                                                              │
│ YOLOv8 TensorRT / ONNX                                      │
│          ↓                                                   │
│ ByteTrack Object Tracking                                    │
│          ↓                                                   │
│ N-Frame Violation Confirmation                               │
│          ↓                                                   │
│ License Plate Detection                                     │
│          ↓                                                   │
│ Perspective Rectification                                   │
│          ↓                                                   │
│ OCR + Regex Validation                                      │
└──────────────────────────────┬───────────────────────────────┘
                               │
                         REST + WebSocket
                               │
┌──────────────────────────────▼───────────────────────────────┐
│                 BACKEND API & DATA LAYER                     │
│                                                              │
│ FastAPI + PostgreSQL                                        │
│ Authentication / RBAC                                       │
│ Violations / Cameras / Vehicles / Challans                  │
│ Analytics / Alerts                                          │
│ Evidence Storage: S3 / MinIO                               │
│ Cache: Redis                                                │
└──────────────┬──────────────────────────────┬────────────────┘
               │                              │
┌──────────────▼───────────────┐  ┌───────────▼────────────────┐
│     OFFICER DASHBOARD        │  │    CITIZEN / MOBILE PORTAL │
│                              │  │                            │
│ Live Monitoring              │  │ Report Upload              │
│ Violation Search             │  │ Challan Lookup              │
│ Verification                 │  │ Payment / Appeal            │
│ Challans                     │  │                            │
│ Analytics & Heatmaps         │  │                            │
│ Administration               │  │                            │
└──────────────────────────────┘  └────────────────────────────┘
```

The architecture is designed to separate inference from application services, allowing individual components to be optimized, scaled, or replaced independently.

---

# 3. P0 — Essential System Components

The P0 components constitute the minimum functionality required to transform the Phase-I prototype into a complete traffic-monitoring system.

## 3.1 Object Tracking and Violation De-duplication

### Objective

Eliminate duplicate violation records and provide temporal consistency to detections.

### Proposed Implementation

ByteTrack or OC-SORT should be integrated into the motorcycle-detection pipeline. Each detected motorcycle will receive a persistent `track_id`.

Violation confirmation should be based on temporal evidence rather than a single frame. A violation can, for example, be confirmed when it is detected in **K out of N consecutive frames**, such as 3 out of 5 frames.

The system should subsequently log a violation only once per `track_id`, or once within a configurable time interval.

### Required Changes

* Add `detection/tracker.py`.
* Modify `motorcycle_pipeline.py`.
* Modify `violation_logic.py` to maintain `track_id` and frame history.
* Replace direct CSV logging with persistent database logging.

### Candidate Libraries

* `supervision` with `ultralytics` tracking.
* `boxmot` for ByteTrack or BoT-SORT.

This component directly addresses one of the most significant Phase-I limitations: repeated logging of the same physical violation across multiple frames.

---

## 3.2 Backend API, Database, and Evidence Storage

### Proposed Technology Stack

* **Backend:** FastAPI
* **ORM:** SQLAlchemy
* **Database:** PostgreSQL
* **Cache:** Redis
* **Evidence storage:** MinIO / S3-compatible object storage
* **Deployment:** Docker Compose

### Core Database Entities

The initial schema should include:

* `cameras`
* `violations`
* `vehicles`
* `challans`
* `users`

### Core API Endpoints

```text
POST   /api/ingest/frame
GET    /api/violations
GET    /api/violations/{id}
PATCH  /api/violations/{id}/verify
POST   /api/challans
GET    /api/challans/{id}/pdf
GET    /ws/live/{camera_id}
```

The violation search endpoint should support filtering by:

* License plate
* Violation type
* Camera
* Date/time range

### Logging Migration

The existing `ViolationLogger` should be replaced with a `DBLogger` that:

1. Stores violation metadata in PostgreSQL.
2. Stores evidence images and crops in MinIO.
3. Retains CSV export functionality for compatibility and offline analysis.

### Authentication

JWT-based authentication should be implemented with three initial roles:

* `admin`
* `officer`
* `viewer`

---

# 4. Web-Based Monitoring Dashboard

A React or Next.js frontend with Tailwind CSS should provide the primary interface for system monitoring.

## 4.1 Required Pages

### 1. Live Monitoring

A multi-camera interface displaying:

* Live video feeds.
* Detection and tracking overlays.
* Track IDs.
* FPS.
* Camera connectivity/status indicators.

### 2. Violation Feed

Each violation should be displayed as a card containing:

* Evidence thumbnail.
* License plate.
* Violation type.
* Camera.
* Timestamp.
* Detection confidence.

Selecting a violation should open a detailed view containing the complete evidence image, license-plate crop, and officer verification controls.

### 3. Search

The system should support searching by:

* License plate.
* Date range.
* Violation type.
* Camera.

Fuzzy plate matching should be considered to accommodate minor OCR errors.

### 4. Challan Management

The interface should provide:

* Challan listing.
* PDF generation.
* Payment status.
* Contestation status.

### 5. Analytics

The dashboard should display:

* Violations by hour.
* Violations by day.
* Violations by type.
* Violations by camera.
* Traffic violation hotspots.

Recharts can be used for graphical visualization.

The dashboard converts the existing command-line-oriented pipeline into an accessible system that can be demonstrated by non-technical users.

---

# 5. OCR Reliability Enhancement

License-plate recognition is a critical component because incorrect OCR results directly affect the usefulness of automated challan generation.

The existing EasyOCR pipeline should be retained initially and enhanced with:

1. Perspective or affine rectification of the detected license-plate quadrilateral.
2. Two- to three-times image upscaling.
3. CLAHE-based contrast enhancement.
4. Indian license-plate format validation.
5. Character-confusion correction.
6. OCR confidence thresholds.
7. Explicit plate status classification.

A preliminary validation pattern may be implemented as:

```text
^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$
```

Common OCR confusions can be handled through mappings such as:

```text
O ↔ 0
I ↔ 1
S ↔ 5
B ↔ 8
```

The system should classify OCR results as either:

* `confirmed`
* `unreadable`

### Optional Advanced Upgrade

If resources permit, EasyOCR can be replaced with PaddleOCR or a specialized license-plate recognition pipeline such as PARSeq/LPRNet fine-tuned for Indian plates.

A before-and-after OCR accuracy evaluation should be included in the final project report.

---

# 6. Automated E-Challan Module

The challan subsystem should connect the AI detection pipeline with the backend and evidence-management infrastructure.

## 6.1 Core Functionality

A mock RTO database can initially provide:

* Vehicle owner information.
* Contact information.
* Vehicle registration details.

Violation-specific fines should be configurable. For demonstration purposes, the current roadmap proposes example values such as:

* No Helmet — ₹1,000
* Triple Riding — ₹2,000

These values should remain configurable rather than hard-coded.

## 6.2 Challan Lifecycle

The system should implement the following state machine:

```text
Detected
   ↓
Verified
   ↓
Challan Issued
   ↓
Paid / Contested
   ↓
Closed
```

## 6.3 Evidence and Notifications

Each challan PDF should contain:

* Violation information.
* Vehicle/license-plate details.
* Evidence thumbnails.
* Relevant timestamps.
* QR code.

A notification mechanism should also be implemented. For a demonstration environment, a Telegram bot, together with console-based logging, is sufficient to demonstrate the notification workflow.

---

# 7. P1 — Differentiating Capabilities

After completing the P0 implementation, three to four P1 features should be selected based on available development time and dataset availability.

## 7.1 Additional Violation Categories

| Violation                     | Proposed Method                                           | Difficulty  |
| ----------------------------- | --------------------------------------------------------- | ----------- |
| Mobile-phone use while riding | Detect phone near face ROI or use pose/object association | Medium      |
| Seatbelt violation            | Add car and seatbelt/no-seatbelt classes                  | Medium      |
| Signal jumping                | Stop-line ROI + traffic-light state + track crossing      | Medium–Hard |
| Wrong-way/lane violation      | Homography + motion direction analysis                    | Hard        |
| Overspeeding                  | Pixel-to-meter calibration + track displacement/time      | Hard        |
| No/fake plate                 | Plate-detector confidence analysis                        | Easy        |

For a three-person team, the recommended combination is:

1. Mobile-phone detection.
2. Seatbelt detection.
3. Signal-jump detection at a single junction.

Overspeeding should be avoided unless appropriately calibrated video data is available.

---

# 8. Night-Time and Adverse-Weather Robustness

The system should be evaluated and improved under challenging environmental conditions.

## 8.1 Preprocessing

Potential preprocessing techniques include:

* CLAHE.
* Zero-DCE.
* Retinex-based low-light enhancement.

## 8.2 Training Augmentation

Training data should include:

* Night scenes.
* Rain.
* Fog.
* Motion blur.
* Variable brightness.

Albumentations can be used to introduce these augmentations.

Approximately **500–1,000 night-time frames** should be collected if feasible.

## 8.3 Evaluation

The final report should explicitly compare day-time and night-time detection performance using metrics such as mAP.

This provides quantitative evidence addressing one of the primary limitations identified during Phase I.

---

# 9. Improved Rider–Motorcycle Association

The current face-based rider-counting approach can fail when riders are rear-facing, partially occluded, or when their faces are not visible.

A potential solution is to run YOLOv8-Pose inside each motorcycle crop and identify rider keypoint clusters associated with the motorcycle.

The proposed approach would:

1. Detect the motorcycle.
2. Run pose estimation inside its crop.
3. Identify person/keypoint clusters.
4. Associate riders with the motorcycle using spatial overlap.
5. Compare results with the existing face-counting approach.

The existing logic should remain available as a fallback.

An A/B evaluation should be performed to quantify the improvement in rider-counting accuracy.

---

# 10. Model Optimization and Edge Deployment

The AI models should be exported and optimized for deployment on resource-constrained surveillance hardware.

## Proposed Pipeline

```text
YOLOv8
  ↓
ONNX
  ↓
TensorRT / OpenVINO
  ↓
FP16 / INT8 Quantization
  ↓
Edge Deployment
```

Potential target platforms include:

* NVIDIA Jetson Orin Nano.
* Raspberry Pi 5.
* Coral accelerator, subject to hardware availability.

If dedicated hardware is unavailable, an equivalent "edge mode" can be demonstrated on a laptop using a TensorRT engine and an offline video source.

The evaluation should report:

* Model size.
* Inference latency.
* Throughput.
* mAP.
* Accuracy degradation after quantization.

This provides evidence for the system's suitability for offline and standard surveillance-hardware deployment.

---

# 11. Analytics and Traffic Hotspot Analysis

The system should provide geographical and temporal analytics.

A Leaflet/OpenStreetMap-based interface can display:

* Camera locations.
* Violation-count-scaled camera markers.
* Violation heatmaps.
* Time-based filtering.

Additional analytics should include:

* Peak violation hours.
* Repeat violations associated with the same plate.
* False-positive rates by camera.
* Daily violation summaries.

Daily reports should be exportable in PDF and Excel formats.

---

# 12. Human-in-the-Loop Verification

Automated enforcement should incorporate an officer-verification stage.

Officers should be able to:

* Approve violations.
* Reject false positives.
* Correct OCR results.
* Provide feedback on system decisions.

The verification result should be stored in the database using states such as:

```text
verified
false_positive
```

The collected verification data can subsequently be used to construct an active-learning queue.

A useful dashboard metric would compare:

**Model confidence vs. Officer agreement**

This provides an additional evaluation dimension beyond conventional object-detection metrics.

---

# 13. P2 — Advanced Extensions

P2 features should only be implemented after the P0 and selected P1 objectives have been completed.

Potential extensions include:

### 13.1 Citizen Reporting Application

A Flutter, React Native, or PWA application allowing citizens to upload traffic-violation images/videos for automated analysis.

### 13.2 Stolen-Vehicle Detection

An ANPR-linked watchlist could generate alerts when a detected plate matches a registered stolen-vehicle record.

### 13.3 Regional and Voice-Based Interface

A Hindi/Gujarati interface could improve accessibility and provide a locally relevant smart-city feature.

### 13.4 Video Summarization

The system could process several hours of footage and provide a condensed timeline containing only detected violations.

### 13.5 Cross-Camera Vehicle Re-identification

The same vehicle could potentially be identified across multiple cameras using license-plate matching and re-identification, allowing route visualization.

### 13.6 Research Publication

The project could support a research-paper or patent-oriented contribution through:

* Ablation studies of ADown, C2f-FasterNet, and LSCD-Head.
* Edge-device benchmarking.
* System-level evaluation.
* MLflow-based experiment tracking.

---

# 14. Proposed 12–16 Week Development Plan

The following schedule assumes a three-person development team.

| Timeline    | Work Package                                                                        | Responsibility |
| ----------- | ----------------------------------------------------------------------------------- | -------------- |
| Weeks 1–2   | Backend skeleton, database migration, Docker Compose, authentication                | Person A       |
| Weeks 1–2   | ByteTrack integration, K-of-N confirmation, de-duplication evaluation               | Person B       |
| Weeks 1–3   | Dashboard v1: live view, violation feed, search, detail modal                       | Person C       |
| Weeks 3–5   | OCR improvements, challan PDF, notifications                                        | A + B          |
| Weeks 4–7   | Phone/seatbelt dataset creation, training and evaluation                            | B + C          |
| Weeks 4–7   | Analytics and hotspot mapping                                                       | A              |
| Weeks 7–9   | Night-time augmentation and TensorRT/ONNX optimization                              | B              |
| Weeks 7–10  | Dashboard v2: challan workflow, analytics, camera administration, verification      | C              |
| Weeks 10–12 | Multi-camera support, HLS, monitoring, CI, final demonstration, report Chapters 5–6 | All            |
| Weeks 12–16 | Buffer: final testing, viva setup, poster, paper draft                              | All            |

The development should remain milestone-driven, with the P0 feature set locked before significant P1/P2 development begins.

### Suggested Team Allocation

* **Himanshu:** AI, tracking, and edge deployment.
* **Aryan:** Backend, DevOps, and challan infrastructure.
* **Ayush:** Frontend, mobile functionality, and analytics.

Responsibilities may be adjusted based on individual strengths and workload.

---

# 15. Proposed Software Architecture and File Structure

```text
backend/
    FastAPI application
    Database models
    API routes
    Authentication
    Challan generation

frontend/
    Next.js dashboard

detection/
    tracker.py
        ByteTrack integration
        Track IDs
        K-of-N confirmation

    plate_rectify.py
        Perspective correction
        Super-resolution

    signal_logic.py
        Stop-line ROI
        Traffic-light state
        Optional signal-jump detection

    speed_estimator.py
        Homography
        Speed estimation

violation_logic.py
    Track-history processing
    Pose-based rider counting

motorcycle_pipeline.py
    Tracking
    Pose estimation
    Plate rectification

utils/ocr_utils.py
    Plate validation
    Character-confusion mapping
    Confidence processing

utils/logger.py
    DBLogger
    CSV export

docker-compose.yml
Dockerfiles
.env.example

tests/
    test_tracker_dedup.py
    test_plate_regex.py
```

These changes maintain a clear separation between detection, business logic, storage, and presentation layers.

---

# 16. Demonstration and Viva Strategy

The final demonstration should be structured as a short, reproducible end-to-end workflow.

### Step 1 — Live Detection

Play approximately 30 seconds of a junction video through the dashboard's live-monitoring interface.

Demonstrate:

* Vehicle detection.
* Helmet detection.
* Track IDs.
* Violation identification.

### Step 2 — De-duplication

Demonstrate that the same motorcycle produces **one violation record rather than multiple records for individual frames**.

The corresponding database entry should be shown directly.

### Step 3 — Verification and Challan Generation

Open the violation and display:

* Full evidence image.
* License-plate crop.
* OCR result.
* OCR confidence.

Approve the violation and generate the challan PDF.

### Step 4 — Notification

Demonstrate delivery of the corresponding notification through the configured notification channel.

### Step 5 — Analytics

Navigate to the analytics dashboard and demonstrate:

* Peak violation hours.
* Violation counts.
* Hotspot visualization.

### Step 6 — Night-Time Evaluation

Enable the night-processing mode and demonstrate the difference between the baseline and enhanced pipeline.

### Step 7 — Edge Demonstration

If edge hardware is available, disconnect the system from the internet and demonstrate continued inference on the edge device.

The entire workflow should be rehearsed as a **five-minute demonstration**, with emphasis on the complete transition from detection to verified violation and challan generation.

---

# 17. Risk Assessment and Mitigation

| Risk                       | Mitigation                                                                                                   |
| -------------------------- | ------------------------------------------------------------------------------------------------------------ |
| RTSP cameras unavailable   | Support video files and webcam input as camera sources                                                       |
| Poor OCR on small plates   | Display explicit plate status and allow officer correction                                                   |
| Excessive project scope    | Freeze P0 during Weeks 1–5 and define a P1 drop list                                                         |
| Lack of GPU infrastructure | Use frame skipping and TensorRT where available; run backend and database on the same host for demonstration |

Camera configuration should be abstracted from physical hardware so that the system remains demonstrable even without access to actual RTSP surveillance cameras.

---

# 18. Key Decisions Required from the Project Guide

The following points should be discussed with **Dr. Patel** during the next project meeting:

1. Approval of a maximum of two to three additional violation categories, with mobile-phone use, seatbelt violations, and signal jumping as the proposed candidates.
2. Permission to collect or record custom traffic data, including night-time footage, at a selected campus junction.
3. Availability of edge-computing hardware such as Jetson or Raspberry Pi, or access to suitable cloud resources.
4. Confirmation that mock RTO data is acceptable for the challan demonstration, or clarification regarding the required anonymized data format.
5. Confirmation of the intended project target: department-level demonstration, smart-city exhibition, or research-paper submission.

The answer to the final question will determine the required level of experimental evaluation, documentation, and research rigor.

---

# 19. Recommended Execution Strategy

The recommended development sequence is:

**Phase I Prototype**
↓
**P0: Tracking + Backend + Dashboard + OCR + Challan**
↓
**P1: Three High-Value Differentiators**
↓
**System Evaluation and Hardening**
↓
**Edge / Multi-Camera Deployment**
↓
**P2 Extensions, if time permits**
↓
**Final Demonstration + Technical Report + Research Output**

The project should prioritize **depth and reliability over feature count**. Completing the core P0 architecture with robust evaluation will provide substantially greater value than implementing several advanced features superficially.

The immediate priority should therefore be the P0 implementation, followed by the selection of approximately three P1 features. P2 features should only be considered once the core system is stable and the final evaluation pipeline is complete.

*This roadmap is based on the Phase-I project documentation, the existing `detection/` and `utils/` modules, and the identified limitations of the current implementation.*
