# DermaPredict

DermaPredict is a Flask web application that uses a PyTorch convolutional neural network (`SkinCancerCNN`) combined with an optional scikit-learn logistic regression metadata model to estimate whether an uploaded skin lesion image appears **benign** or **potentially malignant**.

> **Medical Disclaimer:** This project is strictly for educational and research purposes. It is **not** a medical device and does **not** provide a formal diagnosis. Always consult a qualified dermatologist or dermapathologist for proper medical evaluation.

## Features

- **Image classification (`SkinCancerCNN`)**: Resizes and converts uploaded images (PNG, JPG, JPEG, WEBP, BMP) to RGB with EXIF orientation handling, then runs inference on CPU or CUDA.
- **Optional metadata fusion**: When age, sex, and lesion location are all provided (and family history is indicated), the app factors in the logistic regression metadata model (`logistic.pkl`).
- **Probability breakdown UI**: Displays predicted class badge, benign vs. malignant probabilities, metadata summary, and live image preview with drag-and-drop upload.
- **JSON API & health check**: Exposes `POST /api/predict` for programmatic inference and `GET /health` for readiness checks.
- **Input validation & safe error handling**: Enforces file type/size limits, validates age/sex/location inputs, and returns proper HTTP status codes (`400`, `413`, `500`).

## Project Structure

```text
DermaPredict-Final-Project/
├── app.py                  # Flask server, routes, validation, inference helpers
├── model.py                # Shared SkinCancerCNN architecture, transform, and CLI trainer
├── skin_cancer_model.pth   # Pre-trained CNN weights
├── logistic.pkl            # Pre-trained scikit-learn metadata model
├── loc.json                # Lesion location label encoding map
├── sex.json                # Sex label encoding map
├── result.json             # Output class label map
├── requirements.txt        # Python runtime dependencies
├── melan (1).ipynb         # Original training notebook
├── templates/              # Jinja2 templates (base, index, image-upload, result, instruction, error)
├── static/css/             # Responsive stylesheets
└── tests/                  # Automated unit and route tests
```

## Setup

1. Create and activate a virtual environment (recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the App

Start the Flask server by running `app.py` (do **not** open the HTML files directly):

```bash
python3 app.py
```

Then open `http://localhost:5000` in your browser.

### Optional Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | Interface to bind |
| `PORT` | `5000` | Port to listen on |
| `FLASK_DEBUG` | `false` | Set to `true` to enable Flask debug mode |
| `MAX_UPLOAD_MB` | `10` | Maximum allowed upload size in MB |

## API Endpoints

- `GET /health` — Returns service and model load status:
  ```json
  {
    "status": "ok",
    "model_loaded": true,
    "metadata_model_loaded": true,
    "device": "cpu"
  }
  ```
- `POST /api/predict` — Multipart form request with required `file` and optional `history` (`Yes`/`No`), `age`, `sex`, and `location`. Returns JSON with `predicted_class`, `label`, `display_label`, `confidence`, `probabilities`, and `metadata`.

## Running Tests

```bash
pip install pytest
pytest
```

## Retraining the CNN

`model.py` can also be invoked as a script against an `ImageFolder`-structured dataset:

```bash
python3 model.py --data-dir path/to/train --epochs 10 --batch-size 64 --lr 0.001 --output skin_cancer_model.pth
```

## Known Limitations

- The CNN is a lightweight 2-layer architecture trained on `64×64` images and is not clinically validated.
- `logistic.pkl` was originally serialized with `scikit-learn 1.2.2`; newer major versions may emit version warnings when loading. If loading fails in a given environment, the app logs a warning and falls back to CNN-only inference (reflected in `/health`).
