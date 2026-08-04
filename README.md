# 🛰️ Remote Sensing Image Classification

An end-to-end deep learning system that classifies **land-use patterns from satellite imagery** using the **EuroSAT** dataset and a fine-tuned **ResNet50** model, deployed as a premium **Flask web application**.

---

## 🌍 Overview

This project classifies satellite images into **10 land-use categories**:

| Class | Description |
|-------|-------------|
| AnnualCrop | Seasonal agricultural fields |
| Forest | Dense tree cover |
| HerbaceousVegetation | Grasslands and shrubs |
| Highway | Road networks |
| Industrial | Factories and commercial zones |
| Pasture | Grazing lands |
| PermanentCrop | Orchards and vineyards |
| Residential | Housing and urban areas |
| River | Water channels |
| SeaLake | Large water bodies |

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train_model.py
```

This will:
- Download the EuroSAT RGB dataset (~90 MB)
- Train a ResNet50 model via transfer learning
- Save the trained model to `models/eurosat_resnet50.keras`
- Generate training plots in `outputs/`

### 3. Evaluate the Model

```bash
python evaluate_model.py
```

Generates confusion matrix, classification report, and sample prediction visualizations.

### 4. Run the Web App

```bash
python app.py
```

Visit **http://localhost:5000** to upload satellite images and get instant classification results with Grad-CAM explainability heatmaps.

---

## 🏗️ Project Structure

```
MLT PBL/
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── train_model.py            # Training pipeline
├── evaluate_model.py         # Evaluation & visualization
├── app.py                    # Flask web application
├── models/                   # Saved trained model
├── static/
│   ├── css/style.css         # Premium dark-themed UI
│   ├── js/app.js             # Frontend interactivity
│   └── samples/              # Sample satellite images
├── templates/
│   └── index.html            # Main web page
├── utils/
│   ├── __init__.py           # Package init
│   ├── data_loader.py        # Dataset handling
│   ├── model_builder.py      # Model architecture
│   └── grad_cam.py           # Grad-CAM heatmaps
└── outputs/                  # Training outputs
```

---

## 🧠 Model Architecture

- **Base**: ResNet50 pre-trained on ImageNet (frozen initially)
- **Head**: GlobalAveragePooling2D → Dropout(0.3) → Dense(256, ReLU) → Dropout(0.3) → Dense(10, Softmax)
- **Training Strategy**: Two-phase fine-tuning
  1. Train head only (10 epochs, lr=1e-3)
  2. Unfreeze last 20 layers, fine-tune (10 epochs, lr=1e-5)

---

## 📊 Dataset

**EuroSAT** — 27,000 Sentinel-2 satellite images (64×64 px RGB), 10 classes.

- Downloaded automatically via `tensorflow_datasets`
- Resized to 224×224 for ResNet50 input
- Data augmentation: random flips, rotations, brightness/contrast

---

## 🌐 Web Application Features

- **Drag & Drop Upload** — Upload any satellite/aerial image
- **Real-time Classification** — Instant predictions with confidence scores
- **Grad-CAM Heatmaps** — Visual explainability showing where the model focuses
- **Sample Gallery** — Pre-loaded satellite images to test with
- **Dark Theme UI** — Premium glassmorphism design with micro-animations

---

## 📝 License

This project is for educational purposes (MLT PBL).
