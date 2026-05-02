# Crop Disease Detection Project

A deep learning system for detecting and classifying crop diseases from leaf images, built with TensorFlow/Keras and served via a Flask REST API.

---

## Project Structure

```
crop-disease-project/
├── dataset/
│   ├── train/          # Training images (per-class subfolders)
│   ├── val/            # Validation images
│   └── test/           # Test images
├── model/
│   ├── model.h5        # Saved trained model
│   └── labels.json     # Class index → disease name map
├── app/
│   ├── app.py          # Flask API server
│   ├── templates/      # HTML UI
│   └── static/         # CSS & JS assets
├── mobile/
│   └── api_client.js   # JavaScript mobile/web API client
├── utils/
│   ├── preprocess.py   # Image preprocessing utilities
│   ├── augment.py      # Data augmentation helpers
│   └── evaluate.py     # Model evaluation & reporting
├── train.py            # Main training script
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Organise your dataset
#    dataset/train/<ClassName>/image1.jpg ...
#    dataset/val/<ClassName>/image1.jpg ...
#    dataset/test/<ClassName>/image1.jpg ...
```

---

## Dataset Layout

Each class (disease name) must be a subfolder inside `train/`, `val/`, and `test/`:

```
dataset/
  train/
    Healthy/
    TomatoBlight/
    CornRust/
    ...
  val/
    Healthy/
    ...
  test/
    Healthy/
    ...
```

---

## Training

```bash
python train.py
```

Outputs:
- `model/model.h5` — saved Keras model
- `model/labels.json` — class index map
- Training curves plotted to console

---

## Running the API Server

```bash
cd app
python app.py
```

The server starts on `http://localhost:5000`.

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET    | `/`      | Web UI |
| POST   | `/predict` | Upload image → JSON prediction |
| GET    | `/health`  | Server health check |
| GET    | `/classes` | List all disease classes |

### Example Request

```bash
curl -X POST http://localhost:5000/predict \
  -F "file=@leaf.jpg"
```

### Example Response

```json
{
  "success": true,
  "prediction": "TomatoBlight",
  "confidence": 0.94,
  "all_predictions": {
    "Healthy": 0.04,
    "TomatoBlight": 0.94,
    "CornRust": 0.02
  }
}
```

---

## Evaluation

```bash
python -c "from utils.evaluate import run_full_evaluation; run_full_evaluation()"
```

Generates a classification report and confusion matrix.

---

## Mobile / JS Client

The `mobile/api_client.js` module works in any JavaScript environment (React Native, browser, Node):

```js
import CropDiseaseClient from './mobile/api_client.js';

const client = new CropDiseaseClient('http://your-server:5000');
const result = await client.predict(imageFile);
console.log(result.prediction, result.confidence);
```

---

## Model Architecture

- Base: MobileNetV2 (pretrained on ImageNet, fine-tuned)
- Input: 224×224 RGB
- Output: Softmax over N disease classes
- Transfer learning + custom classification head
