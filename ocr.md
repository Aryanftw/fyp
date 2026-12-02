# OCR Engine Upgrade: EasyOCR → PaddleOCR + PARSeq

## What Changed

Replaced the EasyOCR engine with a **dual-engine pipeline** using **PaddleOCR** and **PARSeq** for significantly better Indian license plate recognition.

## Files Modified

| File | Change |
|------|--------|
| [`ocr_utils.py`](file:///d:/Downloads/fyp-zip/finalyearproject/utils/ocr_utils.py) | **Complete rewrite** — swapped EasyOCR for PaddleOCR + PARSeq dual engine |
| [`requirements.txt`](file:///d:/Downloads/fyp-zip/finalyearproject/requirements.txt) | `easyocr` → `paddlepaddle` + `paddleocr` |
| [`detect.py`](file:///d:/Downloads/fyp-zip/finalyearproject/detect.py#L71) | Updated `--ocr_gpu` help text |
| [`motorcycle_pipeline.py`](file:///d:/Downloads/fyp-zip/finalyearproject/detection/motorcycle_pipeline.py#L50) | Updated docstring |
| [`ocr_eval.py`](file:///d:/Downloads/fyp-zip/finalyearproject/evaluation/ocr_eval.py#L39) | Updated error message |

## Architecture

```mermaid
flowchart TD
    A["Plate Crop"] --> B["7 Preprocessing Variants"]
    B --> C["PaddleOCR Engine"]
    B --> D["PARSeq Engine"]
    C --> E["Best PaddleOCR result"]
    D --> F["Best PARSeq result"]
    E --> G["Smart Combiner"]
    F --> G
    G --> H["confusion_fix + normalize"]
    H --> I["validate_plate → confirmed/unreadable"]
```

### Dual Engine Strategy

| Engine | Role | Strength |
|--------|------|----------|
| **PaddleOCR** | Primary — text detection + recognition | Fast, handles multi-line plates, good angle tolerance |
| **PARSeq** | Secondary — recognition-only | State-of-the-art accuracy on distorted/irregular text |

### Smart Combiner Logic (`_pick_best`)
1. **Indian format match wins** — if one engine produces a valid `LL DD L{1-3} DDDD` plate and the other doesn't, the valid one wins
2. **Longer normalised text** — more characters read = more plate captured
3. **Higher confidence** breaks ties

## What Stayed the Same

> [!IMPORTANT]
> **Zero downstream changes needed.** The public API is identical:
> - `read_plate(crop, gpu=False) → str`
> - `read_plate_with_conf(crop, gpu=False) → (text, conf, status)`
> - All preprocessing (rectify, CLAHE, 7 variants) preserved
> - All pure functions (`normalize_plate`, `confusion_fix`, `validate_plate`) unchanged
> - `get_reader()` shim provided for legacy imports

## Installation

```bash
pip install paddlepaddle paddleocr
# PARSeq downloads automatically via torch.hub on first use
```

> [!NOTE]
> PARSeq is loaded lazily via `torch.hub.load("baudm/parseq", ...)` — it downloads the model weights (~50MB) on the first call. No extra pip install needed.

## Why This Is Better Than EasyOCR

- **PaddleOCR** has its own text detector built-in (DB algorithm), giving better text localisation within the plate crop
- **PARSeq** (Permuted Autoregressive Sequence Models) is the current SOTA on scene text benchmarks — it handles perspective distortion, blur, and partial occlusion much better
- The **dual-engine ensemble** approach means if one engine fails on a tricky plate, the other likely gets it right
- Both engines are **actively maintained** (unlike EasyOCR which has slowed development)
