# Remote Sensing Image Classification — End-to-End Product

Build a complete, polished system that trains a CNN on the **EuroSAT** satellite imagery dataset (10 land-use classes) and deploys it as a stunning **Flask web application** where users can upload any satellite/aerial image and get instant classification results.

---

## Architecture Overview

```mermaid
graph LR
    A["📦 Dataset<br/>EuroSAT RGB<br/>27k images"] --> B["🧠 Model Training<br/>ResNet50 Transfer Learning<br/>TensorFlow/Keras"]
    B --> C["📊 Evaluation<br/>Confusion Matrix<br/>Classification Report"]
    B --> D["💾 Saved Model<br/>.keras format"]
    D --> E["🌐 Flask Web App<br/>Upload & Classify<br/>Real-time inference"]
```

### What the User Gets
1. **Training Pipeline** — Jupyter-style Python scripts that download EuroSAT, preprocess, train a ResNet50 model via transfer learning, and produce evaluation plots.
2. **Saved Model** — A trained `.keras` model file ready for inference.
3. **Web Application** — A premium, dark-themed Flask app with:
   - Drag-and-drop image upload
   - Real-time classification with confidence bars
   - Grad-CAM heatmap visualization (shows *where* the model is looking)
   - Sample gallery of satellite images to try
   - Responsive, animated UI

---

## Dataset: EuroSAT RGB

| Property | Detail |
|---|---|
| Source | Sentinel-2 satellite |
| Images | 27,000 (64×64 px RGB) |
| Classes | 10: AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake |
| Download | `tensorflow_datasets` or direct ZIP (~90 MB) |

---

## Proposed Changes

### 1. Project Structure

```
MLT PBL/
├── requirements.txt
├── README.md
├── train_model.py           # Training pipeline
├── evaluate_model.py        # Evaluation & plots
├── app.py                   # Flask web application
├── models/                  # Saved trained model
│   └── (eurosat_resnet50.keras — generated after training)
├── static/
│   ├── css/
│   │   └── style.css        # Premium dark-themed CSS
│   ├── js/
│   │   └── app.js           # Frontend interactivity
│   └── samples/             # Sample satellite images for demo
├── templates/
│   └── index.html           # Main web page
├── utils/
│   ├── __init__.py
│   ├── data_loader.py       # Dataset download & preprocessing
│   ├── model_builder.py     # ResNet50 model architecture
│   └── grad_cam.py          # Grad-CAM heatmap generation
└── outputs/                 # Training outputs (plots, metrics)
    └── (generated during training)
```

---

### 2. Model Training (`train_model.py`)

#### [NEW] [data_loader.py](file:///c:/Users/s2003/OneDrive/Desktop/MLT%20PBL/utils/data_loader.py)
- Download EuroSAT RGB dataset via `tensorflow_datasets`
- Preprocessing: resize to 224×224 (ResNet input), normalize to [0,1]
- Data augmentation: random flips, rotations, brightness/contrast
- 80/10/10 train/val/test split

#### [NEW] [model_builder.py](file:///c:/Users/s2003/OneDrive/Desktop/MLT%20PBL/utils/model_builder.py)
- Load pre-trained ResNet50 (ImageNet weights), freeze base layers
- Add Global Average Pooling → Dropout(0.3) → Dense(256, ReLU) → Dropout(0.3) → Dense(10, Softmax)
- Two-phase training:
  1. Train only the new head (10 epochs, lr=1e-3)
  2. Unfreeze last 20 ResNet layers, fine-tune (10 epochs, lr=1e-5)
- Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

#### [NEW] [train_model.py](file:///c:/Users/s2003/OneDrive/Desktop/MLT%20PBL/train_model.py)
- Orchestrates data loading, model building, training, and saving
- Saves model to `models/eurosat_resnet50.keras`
- Saves training history plots to `outputs/`

---

### 3. Evaluation (`evaluate_model.py`)

#### [NEW] [evaluate_model.py](file:///c:/Users/s2003/OneDrive/Desktop/MLT%20PBL/evaluate_model.py)
- Load saved model, run on test set
- Generate:
  - Confusion matrix heatmap
  - Per-class precision/recall/F1 classification report
  - Sample predictions grid
  - Training accuracy/loss curves
- Save all plots to `outputs/`

---

### 4. Flask Web Application

#### [NEW] [app.py](file:///c:/Users/s2003/OneDrive/Desktop/MLT%20PBL/app.py)
- Flask routes:
  - `GET /` — Serve the main page
  - `POST /predict` — Accept image upload, return JSON with top-5 predictions + Grad-CAM heatmap
  - `GET /samples/<name>` — Serve sample images
- Load model once at startup for fast inference
- Image preprocessing pipeline matching training

#### [NEW] [grad_cam.py](file:///c:/Users/s2003/OneDrive/Desktop/MLT%20PBL/utils/grad_cam.py)
- Generate Grad-CAM heatmap overlay for the predicted class
- Returns base64-encoded heatmap image for the frontend

#### [NEW] [index.html](file:///c:/Users/s2003/OneDrive/Desktop/MLT%20PBL/templates/index.html)
- Hero section with animated satellite imagery background
- Drag-and-drop upload zone with pulse animation
- Results panel with:
  - Predicted class with confidence percentage
  - Animated confidence bars for all 10 classes
  - Grad-CAM heatmap overlay (side-by-side with original)
- Sample gallery carousel with pre-loaded satellite images
- Responsive layout for mobile/desktop

#### [NEW] [style.css](file:///c:/Users/s2003/OneDrive/Desktop/MLT%20PBL/static/css/style.css)
- Dark theme with deep space color palette (#0a0a1a, #1a1a2e, #16213e)
- Glassmorphism cards with backdrop blur
- Gradient accents (teal → purple)
- Smooth micro-animations (hover effects, loading spinners, result reveals)
- Google Fonts: Inter for body, Outfit for headings

#### [NEW] [app.js](file:///c:/Users/s2003/OneDrive/Desktop/MLT%20PBL/static/js/app.js)
- Drag-and-drop file handling with preview
- Fetch API for async prediction requests
- Animated confidence bar rendering
- Image comparison slider for Grad-CAM overlay
- Loading state animations

---

### 5. Supporting Files

#### [NEW] [requirements.txt](file:///c:/Users/s2003/OneDrive/Desktop/MLT%20PBL/requirements.txt)
```
tensorflow>=2.15.0
flask>=3.0.0
numpy
Pillow
matplotlib
seaborn
scikit-learn
tensorflow-datasets
```

#### [NEW] [README.md](file:///c:/Users/s2003/OneDrive/Desktop/MLT%20PBL/README.md)
- Project overview, setup instructions, screenshots
- How to train, evaluate, and run the web app

---

## UI Design Preview

| Element | Design |
|---|---|
| **Theme** | Dark space theme with glassmorphism |
| **Colors** | Background: #0a0a1a → #1a1a2e, Accent: teal-cyan gradient |
| **Typography** | Outfit (headings), Inter (body) from Google Fonts |
| **Upload Zone** | Dashed border with pulse animation, drag-and-drop |
| **Results** | Animated confidence bars, Grad-CAM heatmap side-by-side |
| **Animations** | Fade-in reveals, bar animations, hover lifts, loading spinner |

---

## User Review Required

> [!IMPORTANT]
> **Training time**: Training the ResNet50 model will take **~15-30 minutes on a GPU** or **1-2 hours on CPU**. The scripts will detect and use GPU if available.

> [!IMPORTANT]
> **Pre-trained model**: Since training requires downloading ~90MB of data and significant compute time, the web app will include a **fallback demo mode** that works with sample predictions if no trained model is found. You can train the model at your convenience.

## Open Questions

> [!NOTE]
> 1. **Do you have a GPU available?** (NVIDIA with CUDA) — This affects training time significantly.
> 2. **Would you like me to include a pre-downloaded sample dataset** of ~100 images for quick testing, or rely solely on the full EuroSAT download?
> 3. **Any specific branding** you'd like for the web app (project name, logo, colors)?

---

## Verification Plan

### Automated Tests
```bash
# Install dependencies
pip install -r requirements.txt

# Train the model (generates model file + evaluation plots)
python train_model.py

# Evaluate the model (generates confusion matrix + metrics)
python evaluate_model.py

# Run the web app
python app.py
# Then visit http://localhost:5000
```

### Manual Verification
- Verify training produces accuracy > 90% on test set
- Upload various satellite images through the web UI
- Confirm Grad-CAM heatmaps highlight relevant image regions
- Test drag-and-drop functionality across browsers
- Verify responsive layout on different screen sizes
