# Lung Disease Detection and Explainable AI

A research prototype that classifies chest X-ray images as **COVID**, **Normal**, or **Pneumonia** using classical machine learning. The web app provides predictions from SVM, Random Forest, and KNN models, displays model confidence scores, and offers per-image LIME and supported SHAP explanations.

> **Research use only.** This project is not clinically validated and must not be used to diagnose, treat, or rule out disease.

## Features

- Upload a PNG or JPEG chest X-ray for prediction.
- Run one classifier or compare the available classifiers.
- View predicted classes, class probabilities, and the average probability distribution.
- Generate per-model LIME explanations with local fit quality.
- Generate Random Forest TreeSHAP explanations when validation succeeds.
- Review model and method availability, including explanations that are skipped or fail validation.

## Models and image features

The backend resizes each image to 224 × 224 pixels, converts it to grayscale, and extracts a feature vector using:

- **GLCM** for texture
- **LBP** for local image patterns
- **HOG** for shape and edge structure

The extracted features are passed to the saved classifiers and scaler in `model/`.

## Explainability notes

- LIME is generated for each selected model. Low-fidelity results are marked as skipped and are not presented as dependable explanations.
- TreeSHAP is supported for Random Forest only when its validation check passes.
- SVM SHAP is skipped because a full-feature explanation is impractical and no reduced explanation has passed per-image validation.
- KNN SHAP is skipped because the available approximation did not reliably reproduce predictions.
- Explanations describe model behavior. Feature groups do not identify exact lung regions or establish a diagnosis.

## Project structure

```text
.
├── backend/
│   ├── app.py
│   ├── requirements.txt
│   ├── xai_explanations.py
│   └── xai_artifacts/
├── frontend/
│   ├── src/
│   ├── package.json
│   └── vite.config.ts
├── model/
│   ├── knn_model.pkl
│   ├── rf_model.pkl
│   ├── scaler.pkl
│   └── svm_model.pkl
└── testimages/
```

The `testimages/` directory contains sample images for trying the application. The `model/` directory must contain the saved model and scaler files for predictions to work.

## Requirements

- Python 3.10–3.12
- Node.js 20.19+ or 22.12+
- npm

## Run locally

Start the backend in one terminal:

```bash
cd backend
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**
```bash
source .venv/bin/activate
```

Install the backend dependencies and start Flask:

```bash
python -m pip install -r requirements.txt
python app.py
```

The backend runs at `http://localhost:5000`.

In a second terminal, install and start the frontend:

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL printed in the terminal, typically `http://localhost:5173`.

Keep both the backend and frontend running while using the app.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Check backend availability |
| `POST` | `/predict` | Classify an uploaded image |
| `POST` | `/explain/prepare` | Prepare explanations using a saved prediction context |
| `POST` | `/explain/method` | Generate a selected model and explanation method |

Prediction requests use multipart form data:

| Field | Description |
|---|---|
| `file` | PNG or JPEG image |
| `model` | `svm`, `rf`, `knn`, or `all` |

The frontend connects to the backend at `http://localhost:5000`.

## Troubleshooting

- **Backend reports models unavailable:** Confirm that all required `.pkl` files are present in the project’s `model/` directory.
- **Frontend cannot connect:** Check that Flask is running at `http://localhost:5000`.
- **Prediction context expired:** Run the prediction again before generating explanations. Saved prediction contexts expire after 30 minutes.
- **Dependency installation fails:** Confirm that the installed Python and Node.js versions meet the requirements above.
