# Queue Monitor CV

End-to-end computer vision system for queue length estimation and wait-time forecasting built with **FastAPI**, **Ultralytics YOLO11x** (1280 px high-resolution inference), **OpenCV ROI exclusion zones**, **SQLite/SQLAlchemy**, a lightweight web UI, and an optional live-camera **VK Bot** integration.

## Architecture

```mermaid
flowchart LR
    Client["Web UI / Camera Client"] -->|"POST /predict (image)"| API["FastAPI Backend\n(api/main.py)"]
    API -->|"cv2.imdecode + validation"| YOLO["YOLO11x Detector\n(class=person, conf=0.4, imgsz=1280)"]
    ROI["OpenCV Ignored Zones\n(api/select_zones.py -> ignored_zones.json)"] -->|"Box-center filter"| YOLO
    YOLO -->|"person_count + wait_time"| DB["SQLite History\n(SQLAlchemy)"]
    YOLO -->|"Annotated JPEG Base64"| Client
    VK["Optional VK Bot\n(integrations/vk_bot.py + Playwright)"] -->|"Live stream frame"| YOLO
```

## Fine-Tuning Results

Fine-tuned on the Roboflow Universe queue dataset (`final-queue-length-wait`, v3, CC BY 4.0, 576 annotated images, 20 epochs, `imgsz=640`, `batch=8`). Full training log and plots are included in `training/results/`:

| Metric | Epoch 1 | Epoch 20 (Final) |
|---|---:|---:|
| **Precision (B)** | 0.265 | **0.902** |
| **Recall (B)** | 0.629 | **0.925** |
| **mAP@0.5** | 0.305 | **0.948** |
| **mAP@0.5:0.95** | 0.113 | **0.492** |

![Training Curves](training/results/training_curves.png)
![Confusion Matrix](training/results/confusion_matrix.png)

## Repository Layout

- `api/main.py` – FastAPI inference server (`/predict`, `/history`) with image validation, ROI filtering, and env-configurable CORS/model path.
- `api/database.py` – SQLAlchemy ORM schema and SQLite session management.
- `api/select_zones.py` – Interactive OpenCV tool for drawing exclusion zones (`ignored_zones.json`) to mask staff desks or background corridors.
- `frontend/index.html` – Single-page Drag-and-Drop upload interface with annotated preview and detection history table.
- `training/train_model.py` – YOLO11x fine-tuning script.
- `training/check_base_model.py` – Validation script computing Precision, Recall, mAP@0.5, and F1-score.
- `training/count_boxes.py` – Dataset annotation statistics utility.
- `training/results/` – Exported `results.csv`, `training_curves.png`, and `confusion_matrix.png`.
- `integrations/vk_bot.py` – Optional Playwright + `vkbottle` bot capturing frames from public webcams and serving annotated queue counts on demand.

## Quick Start

### 1. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r api/requirements.txt
```

### 2. Download Weights

Download `yolo11x.pt` (or let Ultralytics auto-download on first run) and place it in `api/` (or point `YOLO_MODEL_PATH` to your fine-tuned `best.pt`):

```bash
# Optional environment configuration
cp .env.example .env
```

### 3. Configure Exclusion Zones (Optional)

```bash
cd api
cp ignored_zones.example.json ignored_zones.json
# Or draw zones interactively on a reference camera frame:
python select_zones.py
```

### 4. Run API & Web UI

```bash
cd api
python main.py
```

Open `frontend/index.html` in a browser (the API listens on `http://localhost:8000`, Swagger UI at `http://localhost:8000/docs`).

### 5. Optional VK Camera Bot

```bash
pip install vkbottle playwright
playwright install chromium
export VK_TOKEN="your_community_token"
python integrations/vk_bot.py
```

## License & Attribution

- Code: **GNU AGPL-3.0** (see [LICENSE](LICENSE)), chosen for full compliance with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Training dataset attribution: Roboflow Universe `final-queue-length-wait-v9mld` v3, licensed under **CC BY 4.0**.
