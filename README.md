# PocketTwin — AI-Based Machine Fault Diagnosis System

An AI solution for MSMEs to detect surface defects in machine components
using smartphone images. Built with TensorFlow and MobileNetV2 (Transfer Learning).

---

## Features

- Surface defect detection using MobileNetV2 (Transfer Learning)
- Supports image file input and live webcam capture
- Confidence score with class-wise breakdown
- Diagnosis history saved to logs/
- Demo mode (works without training for quick testing)
- Designed for low-cost fault diagnosis using smartphone-based data acquisition

---

## Project Structure

```
pockettwin/
├── main.py             # Entry point
├── prepare_data.py     # Setup data folders + generate demo images
├── requirements.txt
├── README.md
├── data/
│   ├── good/           # Training images — normal parts
│   └── defective/      # Training images — faulty parts
├── models/             # Saved trained model (auto-created)
├── test_images/        # Test images (auto-created)
├── logs/               # Diagnosis reports + log files
└── utils/
    ├── detector.py     # MobileNetV2 model + prediction logic
    └── logger.py       # Logging configuration
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare data folders
```bash
python prepare_data.py
```
This creates the folder structure and generates 10+10 synthetic demo images.

### 3. Add real images (for best results)
```
data/good/       ← photos of normal machine parts (50-200 images)
data/defective/  ← photos of defective machine parts (50-200 images)
```
Free datasets:
- MVTec AD Dataset: https://www.mvtec.com/company/research
- Kaggle: search "surface defect detection"
- NEU Surface Defect Database

### 4. Train the model
```bash
python main.py --train
```

### 5. Run diagnosis

**From image file:**
```bash
python main.py --image test_images/sample.jpg
```

**From webcam:**
```bash
python main.py --camera
```

**Interactive mode:**
```bash
python main.py
```

**View diagnosis history:**
```bash
python main.py --report
```

---

## Sample Output

```
┌─────────────────────────────────────────────┐
│           DIAGNOSIS RESULT                  │
├─────────────────────────────────────────────┤
│  Image      : sample_part.jpg               │
│  Status     : 🔴 ALERT                      │
│  Prediction : defective                     │
│  Confidence : 94.23%                        │
│  Time       : 2025-07-15 10:32:11           │
└─────────────────────────────────────────────┘

  Class Scores:
    good            5.77%    █
    defective       94.23%   ██████████████████
```

---

## How It Works

1. **MobileNetV2** pretrained on ImageNet is used as the base model
2. Custom classification head added for good/defective classes
3. Transfer learning — only the top layers are trained
4. Images resized to 224×224 before prediction
5. Cosine similarity used during inference for confidence scoring

---

## Technologies Used

- **Python** — core language
- **TensorFlow / Keras** — deep learning framework
- **MobileNetV2** — lightweight CNN for edge deployment
- **OpenCV** — image capture and preprocessing
- **NumPy** — numerical operations

---

## Future Improvements

- Add audio-based bearing fault detection
- Deploy as REST API using FastAPI
- Build mobile app for direct smartphone capture
- Extend to detect crack, corrosion, and scratch types separately
