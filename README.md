# Traffic Violation Detection and e-Challan

This project detects no-helmet and triple-riding violations from video, tracks motorcycles across frames, and attempts to read number plates. The FastAPI dashboard lets an officer inspect the evidence and verify a case before issuing a sample e-challan PDF.

## Files for inference

Get the project’s trained checkpoint from the project owner or an authorised release. Place it at `training/runs/detect/indian-model-2v640/best.pt` relative to the repository root. The checkpoint tested on Windows is 12,002,298 bytes. Its SHA-256 is `0993540d77ff43eeb7b88ac86a7bebae30d4f3e35e4650ab2a81e66e4fdd716b`. Use trusted checkpoint files.

Use your own short traffic video or a shared demo clip. Git excludes the checkpoint, datasets, videos, generated evidence and local database. Inference needs the checkpoint and a video. Training and evaluation additionally need their datasets and labels.

## Windows PowerShell

Run from the cloned repository. Python 3.13.5 is the version used on the development machine. The commands use Python 3.13.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path 'training/runs/detect/indian-model-2v640','output' | Out-Null
```

Copy `best.pt` to the model directory before starting the dashboard.

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

## Linux or macOS

Use a Python installation with wheels for PyTorch, PaddlePaddle and OpenCV for your architecture. Python 3.13 is the version used by this project on Windows. The steps below are the expected setup on Linux and macOS, where the full workflow has yet to be verified.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
mkdir -p training/runs/detect/indian-model-2v640 output
```

Copy `best.pt` to the model directory, then run this command from the repository root.

```bash
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

On a machine with an NVIDIA GPU, install the matching PyTorch and TorchVision builds in the virtual environment before installing `requirements.txt`. On a CPU-only machine, select the CPU build and use short clips for uploads. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

PaddleOCR loads recognition models on first use and may need internet access to populate its cache. The dashboard also loads styling, fonts and charts from external CDNs. [PaddlePaddle wheel availability](https://pypi.org/project/paddlepaddle/#files)

## Run a local demo

1. Open [the dashboard](http://127.0.0.1:8000/dashboard/) and sign in. A fresh local database seeds `admin` with the demo password `admin123`.
2. Open **Live**, choose a short video, and click **Upload & run**. Review the annotated output and open a case in **Violations**.
3. Verify the case, issue a sample challan, then open **Challans** and click **PDF**.

The server uses SQLite by default and creates `violations.db` locally. To override settings, copy `.env.example` to `.env`, edit the values and add `--env-file .env` to the launch command. The demo uses the loopback address for local access.

To run detection directly from the virtual environment, substitute the path to your video.

```text
python detect.py --model training/runs/detect/indian-model-2v640/best.pt --source demo.mp4 --frame_skip 2 --output_dir output/quickstart
```

Run `python verify_e2e.py` for the unit suites. Run `python verify_e2e.py --video demo.mp4 --backend` with the checkpoint and your clip for the video and backend smoke checks. On Windows you can replace `python` with `.\.venv\Scripts\python.exe`. On Linux and macOS you can use `.venv/bin/python`.
