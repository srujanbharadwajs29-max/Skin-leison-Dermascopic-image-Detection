# Calibrated AI Skin Lesion Diagnosis System

**Academic Institution:** Maharaja Institute of Technology Mysore  
**Department:** Computer Science and Engineering (Artificial Intelligence)  
**Semester:** 5th Semester · **Project Team:** Team 27 · **Academic Year:** 2026–2027  
**Team Members:** Vikas H Y (`4MH24CA058`), Srujan Bharadwaj S (`4MH24CA052`)  
**Project Guide:** Prof. Saritha D

> **Medical Safety Disclaimer:** This application is an academic research and screening-support prototype only. It is **not** a clinically approved diagnostic device, does not provide medical diagnoses or treatment recommendations, and must not replace professional dermatological assessment.

---

## 1. Project Architecture & Folder Structure

```text
.
├── ml/                          # Shared Python AI pipeline (training, calibration, Grad-CAM, inference)
│   ├── constants.py             # Canonical 7-class HAM10000 ordering & normalization constants
│   ├── dataset_audit.py         # KaggleHub download, integrity audit, leak-free lesion_id splits
│   ├── preprocessing.py         # Shared image validation & deterministic 224x224 transforms
│   ├── model.py                 # Lightweight EfficientNetB0 & MobileNetV2 classifiers
│   ├── train.py                 # Reproducible training + validation-only Temperature Scaling
│   ├── calibrate.py             # Temperature Scaling optimizer & ECE / reliability bin computation
│   ├── gradcam.py               # Genuine Grad-CAM targeting final convolutional block
│   ├── evaluate.py              # Untouched test-set evaluation -> artifacts/evaluation_metrics.json
│   └── inference.py             # Shared inference engine used by BOTH FastAPI and Streamlit
├── backend/
│   └── main.py                  # FastAPI + SQLAlchemy backend importing ml/ directly
├── streamlit_app/
│   └── app.py                   # Preserved Streamlit research prototype importing ml/ directly
├── server/                      # Node.js Express + SQLite backend serving React UI & API
│   ├── constants.ts             # Canonical HAM10000 metadata & safety constants
│   ├── db.ts                    # Parameterized node:sqlite storage (non-image metadata, logs, config)
│   ├── auth.ts                  # Scrypt password hashing, first-run bootstrap, Bearer session auth
│   ├── imageValidator.ts        # Safe binary magic-byte & dimension image validator
│   └── artifacts.ts             # Path-confined, Zod-validated experiment artifact manager
├── server.ts                    # Full-stack Express + Vite server (Port 3000) + FastAPI bridge
├── src/                         # React + TypeScript + Tailwind CSS research interface
│   ├── pages/                   # Home, Analyze/Results, Evaluation, HowItWorks, Research, Admin
│   ├── components/              # Responsive 3-zone Layout & Medical Disclaimer Banner
│   ├── lib/api.ts               # Typed REST API client
│   └── types/api.ts             # Shared frontend API schemas
├── tests/
│   ├── backend.test.ts          # Automated Node/Express/SQLite/Auth/Validation integration tests
│   └── test_ml_pipeline.py      # Automated Pytest suite for Python ML pipeline
├── artifacts/                   # Placement directory for trained weights & experiment JSONs
├── requirements.txt             # Python ML, FastAPI & Streamlit dependencies
└── package.json                 # Node.js full-stack dependencies & scripts
```

---

## 2. Canonical HAM10000 Class Ordering

Maintained identically across training, validation, testing, inference, probability charts, confusion matrices, and API responses:

| Index | Code | Lesion Category |
|---|---|---|
| 0 | `nv` | Melanocytic nevi |
| 1 | `mel` | Melanoma |
| 2 | `bkl` | Benign keratosis-like lesions |
| 3 | `bcc` | Basal cell carcinoma |
| 4 | `akiec` | Actinic keratoses / intraepithelial carcinoma |
| 5 | `vasc` | Vascular lesions |
| 6 | `df` | Dermatofibroma |

---

## 3. Environment Setup & Installation

### Web Application (React + TypeScript + Express + SQLite)
```bash
npm install
cp .env.example .env
```

Key environment variables in `.env`:
- `ADMIN_PASSWORD`: Optional server-side administrator passcode (overrides any first-run claimed password).
- `PYTHON_API_URL`: Optional loopback URL of the local Python FastAPI inference server (e.g., `http://127.0.0.1:8000`).
- `ARTIFACTS_DIR`: Path to trained weights and JSON artifacts (default `./artifacts`).
- `DATABASE_PATH`: Path to SQLite database (default `./data/research_app.sqlite`).

### Python ML, FastAPI & Streamlit Environment (Student Laptop / Google Colab)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 4. Dataset Preparation, Training, Calibration & Evaluation

1. **Download & Audit HAM10000** (uses `kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")` and prevents lesion leakage via `StratifiedGroupKFold` on `lesion_id`):
   ```bash
   python -m ml.dataset_audit --artifacts-dir artifacts --seed 42
   ```
   Generates `artifacts/dataset_audit.json` and `artifacts/splits.csv`.

2. **Train Lightweight CNN & Fit Validation-Only Temperature Scaling**:
   ```bash
   python -m ml.train --backbone efficientnet_b0 --epochs 15 --loss weighted_ce --seed 42
   # Or MobileNetV2 alternative:
   python -m ml.train --backbone mobilenet_v2 --epochs 15 --loss weighted_ce --seed 42
   ```
   Generates:
   - `artifacts/model_best.pt`
   - `artifacts/training_history.json`
   - `artifacts/calibration.json`

3. **Run Untouched Test-Set Scientific Evaluation**:
   ```bash
   python -m ml.evaluate --artifacts-dir artifacts
   ```
   Generates `artifacts/evaluation_metrics.json` (accuracy, per-class precision/recall/F1, 7×7 confusion matrix, ROC-AUC, pre/post-calibration ECE, 10-bin reliability diagrams, measured latency, model size, and representative correct/incorrect Grad-CAM examples).

---

## 5. Startup Commands

### Start Full-Stack Web App (Port 3000)
```bash
npm run dev
# Production build & start:
npm run build && npm start
```

### Start Python FastAPI Inference Server (Port 8000)
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Set `PYTHON_API_URL=http://127.0.0.1:8000` in `.env` (or in the Admin Dashboard) so `/api/analyze` routes validated images directly to the real PyTorch + Temperature Scaling + Grad-CAM engine.

### Start Preserved Streamlit Research Prototype
```bash
streamlit run streamlit_app/app.py
```

---

## 6. REST API Endpoints

| Endpoint | Method | Auth | Purpose |
|---|---|---|---|
| `/api/health` | GET | Public | Backend health, SQLite status, artifact & FastAPI bridge readiness |
| `/api/model-info` | GET | Public | Canonical class order, architecture specs, calibration metadata |
| `/api/dataset-stats` | GET | Public | Audited HAM10000 dataset statistics from `dataset_audit.json` |
| `/api/evaluation` | GET | Public | Measured test-set metrics or `"Evaluation results are not available yet."` |
| `/api/analyze` | POST | Public | Safe magic-byte validation, duplicate guard, live inference or honest `503 MODEL_ARTIFACT_MISSING` |
| `/api/admin/auth-status` | GET | Public | Checks whether admin password is env-configured, claimed, or unclaimed |
| `/api/admin/bootstrap` | POST | Public (one-time) | Claims initial admin password via `scrypt` when unclaimed |
| `/api/admin/login` | POST | Public | Verifies credentials and issues Bearer session token |
| `/api/admin/logout` | POST | Bearer | Revokes active admin session |
| `/api/admin/overview` | GET | Bearer | System diagnostics, artifact status, privacy-safe analysis & error logs |
| `/api/admin/config` | PATCH | Bearer | Updates upload size cap, duplicate window, and localhost FastAPI bridge URL |
| `/api/admin/artifacts/:kind` | POST/DELETE | Bearer | Imports or clears schema-validated JSON artifacts |

---

## 7. Security, Privacy & Database Design

- **Zero Image Retention:** Uploaded dermoscopic images are processed strictly inside volatile memory (`multer.memoryStorage()`) and discarded immediately after the request finishes.
- **SQLite Schema (`data/research_app.sqlite`):** Stores `admin_credentials` (scrypt hash + salt), `admin_sessions` (SHA-256 token hashes), `analysis_logs` (SHA-256 request prefix, dimensions, status, prediction code, numeric confidence, latency), `error_logs`, and `app_config`. All queries use parameterized prepared statements.
- **Admin Authentication:** Bearer tokens are held strictly in browser memory (never persisted in `localStorage` or `sessionStorage`).

---

## 8. Running Automated Tests

```bash
# Node/Express API, image validation, SQLite, auth & artifact tests:
npm test

# TypeScript static typecheck & production build:
npm run lint
npm run build

# Python ML pipeline tests (in Python venv):
pytest tests/test_ml_pipeline.py
```

---

## 9. Known Limitations & Troubleshooting

- **Missing Trained Model Artifacts:** If `artifacts/model_best.pt` or the local FastAPI server is not running, `/api/analyze` intentionally returns HTTP `503 MODEL_ARTIFACT_MISSING` after validating the uploaded image instead of fabricating probabilities or Grad-CAM heatmaps.
- **Optional Segmentation:** Pixel-level U-Net segmentation is explicitly disabled unless compatible annotated lesion masks are provided.
- **Domain Shift:** Dermoscopic models trained on HAM10000 do not generalize directly to unconstrained smartphone photography or underrepresented clinical skin tones.
