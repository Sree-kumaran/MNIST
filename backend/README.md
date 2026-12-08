# DigitMind FastAPI Backend

Modular FastAPI inference service for **DigitMind — Real-Time Handwritten Digit Recognition**, integrated with the verified MNIST ANN architecture from `D:\Notebook\MNIST.ipynb` (Cell 3 & Cell 10) and trained weights in `D:\Model\MNIST_ann\outputs\`.

---

## 1. Project Structure

```text
d:\MNIST\
├── .env                         # Frontend env: VITE_API_BASE_URL=http://127.0.0.1:8000
├── .env.example
├── src/                         # Existing React + Vite frontend
└── backend/
    ├── .venv/                   # Python 3.12 virtual environment (PyTorch CPU + FastAPI)
    ├── app/
    │   ├── __init__.py
    │   ├── config.py            # Settings, Path resolution, config.json parser
    │   ├── schemas.py           # Pydantic request/response schemas
    │   ├── preprocessing.py     # Base64 PNG decode, RGBA->black composite, MNIST normalization
    │   ├── model_definition.py  # Verified ANN(nn.Module) from MNIST.ipynb Cell 3
    │   ├── model_loader.py      # Startup checkpoint loader (weights_only=True, strict=True)
    │   ├── inference.py         # Forward pass, softmax probabilities, output checks
    │   └── main.py              # FastAPI app, CORS, /api/health, /api/predict
    ├── tests/
    │   ├── test_health.py
    │   ├── test_model_loader.py
    │   ├── test_preprocessing.py
    │   └── test_prediction.py
    ├── .env.example
    ├── requirements.txt
    └── README.md
```

---

## 2. Purpose of Each Model Artifact (`D:\Model\MNIST_ann\outputs\`)

All original artifacts remain intact in `D:\Model\MNIST_ann\outputs\`:

| Artifact | Purpose & Backend Usage |
|---|---|
| `saved_model.pth` | Trained PyTorch `OrderedDict` state dictionary from best epoch (13). Loaded once at startup into `ANN(hidden1=256, hidden2=128, num_classes=10)` with `strict=True`. |
| `config.json` | Defines architecture parameters (`architecture="ANN"`, `hidden1=256`, `hidden2=128`, `num_classes=10`, `input_shape=[1, 28, 28]`), normalization (`mean=0.1307`, `std=0.3081`), and `pixel_convention="white digit (255) on black background (0)"`. |
| `training_metrics.json` | Per-epoch training/validation loss & accuracy history. Preserved as a training artifact; not loaded for inference. |
| `test_metrics.json` | Evaluated test accuracy (`98.08%`), loss, per-class precision/recall/F1, confusion matrix, and CPU latency. Preserved as evaluation documentation; not recalculated or loaded as weights. |
| `training_curves.png` | Training & validation curve visualization. Preserved only. |
| `confusion_matrix.png` | 10-class confusion matrix plot. Preserved only. |
| `misclassified.png` | Sample misclassified test digits. Preserved only. |

---

## 3. Python Environment Setup (Windows)

On this machine, Python 3.14's PyTorch `_C` extension is blocked by a Windows Application Control policy. A dedicated **Python 3.12** virtual environment (`d:\MNIST\backend\.venv`) is configured where PyTorch CPU (`2.15.0+cpu`) imports and runs cleanly:

```powershell
cd d:\MNIST\backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

---

## 4. Dependency Installation

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 5. Model Artifact Path Configuration

Set `MODEL_ARTIFACT_DIR` so the backend locates `config.json` and `saved_model.pth` regardless of working directory:

```powershell
$env:MODEL_ARTIFACT_DIR = "D:\Model\MNIST_ann\outputs"
$env:CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
```

---

## 6. Startup Commands (Windows)

**Terminal 1 — FastAPI Backend:**

```powershell
cd d:\MNIST\backend
$env:MODEL_ARTIFACT_DIR = "D:\Model\MNIST_ann\outputs"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — React + Vite Frontend:**

```powershell
cd d:\MNIST
npm run dev
```

Open `http://127.0.0.1:5173` (or `http://localhost:5173`) in your browser.

---

## 7. API Endpoints & Examples

### `GET /api/health`

```json
{
  "status": "ok",
  "model_loaded": true,
  "inference_ready": true,
  "device": "cpu",
  "detail": null
}
```

### `POST /api/predict`

Accepts a 28×28 PNG (raw base64 or `data:image/png;base64,...`), composites RGBA onto opaque black `(0, 0, 0, 255)`, converts to grayscale, scales to `[0, 1]`, and normalizes with `(x - 0.1307) / 0.3081`:

```json
{
  "image": "<BASE64_ENCODED_PNG_DATA>"
}
```

Returns HTTP `200`:

```json
{
  "predicted_digit": 7,
  "confidence": 0.9999,
  "probabilities": {
    "0": 0.0, "1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0,
    "5": 0.0, "6": 0.0, "7": 0.9999, "8": 0.0, "9": 0.0
  }
}
```

---

## 8. Frontend Environment Configuration

In `d:\MNIST\.env` (copied from `.env.example`):

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

---

## 9. Testing

Run the automated backend suite from `d:\MNIST\backend`:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 10. Environment Notes

- Python 3.14 on this system triggers a Windows Application Control block on `torch._C`; always launch the backend using `d:\MNIST\backend\.venv\Scripts\python.exe` (Python 3.12).
