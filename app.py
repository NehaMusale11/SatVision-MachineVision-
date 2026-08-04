"""
Flask Web Application for Remote Sensing Image Classification
Upload satellite images and get instant classification with Grad-CAM visualization.
"""

import sys
import os
import io
import json
import base64
import numpy as np
from PIL import Image

# Force UTF-8 encoding for Windows console output
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')


from flask import Flask, render_template, request, jsonify, send_from_directory

import tensorflow as tf

from utils.data_loader import CLASS_NAMES, IMG_SIZE, preprocess_single_image
from utils.grad_cam import generate_gradcam_base64


app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload
app.config['UPLOAD_FOLDER'] = 'uploads'

# Global model variable
model = None

# Class descriptions for the UI
CLASS_DESCRIPTIONS = {
    'AnnualCrop': 'Seasonal agricultural fields with annual harvesting cycles',
    'Forest': 'Dense tree cover including deciduous and coniferous forests',
    'HerbaceousVegetation': 'Grasslands, meadows, and low-growing vegetation',
    'Highway': 'Major road networks and transportation corridors',
    'Industrial': 'Factories, warehouses, and commercial/industrial zones',
    'Pasture': 'Grazing lands used for livestock farming',
    'PermanentCrop': 'Orchards, vineyards, and permanent plantation crops',
    'Residential': 'Housing areas, suburbs, and urban residential zones',
    'River': 'Natural water channels and river systems',
    'SeaLake': 'Large water bodies including seas, lakes, and reservoirs'
}

# Class icons (emoji) for the UI
CLASS_ICONS = {
    'AnnualCrop': '🌾',
    'Forest': '🌲',
    'HerbaceousVegetation': '🌿',
    'Highway': '🛣️',
    'Industrial': '🏭',
    'Pasture': '🐄',
    'PermanentCrop': '🍇',
    'Residential': '🏘️',
    'River': '🏞️',
    'SeaLake': '🌊'
}


def load_model_if_needed():
    """Load the trained model (lazy loading)."""
    global model
    if model is None:
        model_path = os.path.join('models', 'eurosat_resnet50.keras')
        if os.path.exists(model_path):
            print("📦 Loading trained model...")
            model = tf.keras.models.load_model(model_path)
            print("✅ Model loaded successfully!")
        else:
            print("⚠️  No trained model found at", model_path)
            print("   Run 'python train_model.py' first.")
    return model


@app.route('/')
def index():
    """Serve the main page."""
    model_loaded = os.path.exists(os.path.join('models', 'eurosat_resnet50.keras'))
    return render_template('index.html',
                           class_names=CLASS_NAMES,
                           class_descriptions=CLASS_DESCRIPTIONS,
                           class_icons=CLASS_ICONS,
                           model_loaded=model_loaded)


@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and return classification results."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Check file type
    allowed_extensions = {'png', 'jpg', 'jpeg', 'tif', 'tiff', 'bmp', 'webp'}
    ext = file.filename.rsplit('.', 1)[-1].lower() if '.' in file.filename else ''
    if ext not in allowed_extensions:
        return jsonify({'error': f'Unsupported file type: .{ext}'}), 400
    
    try:
        # Load model
        loaded_model = load_model_if_needed()
        if loaded_model is None:
            return jsonify({
                'error': 'Model not found. Please train the model first by running: python train_model.py'
            }), 503
        
        # Read and process the image
        image_bytes = file.read()
        pil_image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Save original image as base64 for frontend display
        original_resized = pil_image.resize((224, 224))
        buf = io.BytesIO()
        original_resized.save(buf, format='PNG')
        buf.seek(0)
        original_base64 = base64.b64encode(buf.read()).decode('utf-8')
        
        # Preprocess for model
        img_array = preprocess_single_image(pil_image)
        
        # Get predictions
        predictions = loaded_model.predict(img_array, verbose=0)[0]
        
        # Build results
        results = []
        for i, (class_name, confidence) in enumerate(zip(CLASS_NAMES, predictions)):
            results.append({
                'class': class_name,
                'confidence': float(confidence),
                'percentage': f"{float(confidence) * 100:.2f}%",
                'description': CLASS_DESCRIPTIONS.get(class_name, ''),
                'icon': CLASS_ICONS.get(class_name, '🌍')
            })
        
        # Sort by confidence (descending)
        results.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Get top prediction
        top_prediction = results[0]
        pred_index = CLASS_NAMES.index(top_prediction['class'])
        
        # Generate Grad-CAM heatmap
        gradcam_base64, _ = generate_gradcam_base64(
            loaded_model, img_array, pil_image, pred_index=pred_index
        )
        
        return jsonify({
            'success': True,
            'predictions': results,
            'top_class': top_prediction['class'],
            'top_confidence': top_prediction['confidence'],
            'top_icon': top_prediction['icon'],
            'top_description': top_prediction['description'],
            'original_image': original_base64,
            'gradcam_image': gradcam_base64
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


@app.route('/predict_sample/<sample_name>', methods=['POST'])
def predict_sample(sample_name):
    """Predict on a pre-loaded sample dataset image."""
    try:
        sample_filename = f"{sample_name.lower()}.jpg"
        sample_path = os.path.join('static', 'samples', sample_filename)
        
        if not os.path.exists(sample_path):
            return jsonify({'error': f'Sample image not found: {sample_name}'}), 404
        
        # Load model
        loaded_model = load_model_if_needed()
        if loaded_model is None:
            return jsonify({
                'error': 'Model not found. Please train the model first by running: python train_model.py'
            }), 503
        
        # Load PIL image
        pil_image = Image.open(sample_path).convert('RGB')
        
        # Original base64
        original_resized = pil_image.resize((224, 224))
        buf = io.BytesIO()
        original_resized.save(buf, format='PNG')
        buf.seek(0)
        original_base64 = base64.b64encode(buf.read()).decode('utf-8')
        
        # Preprocess
        img_array = preprocess_single_image(pil_image)
        
        # Predict
        predictions = loaded_model.predict(img_array, verbose=0)[0]
        
        # Results
        results = []
        for class_name, confidence in zip(CLASS_NAMES, predictions):
            results.append({
                'class': class_name,
                'confidence': float(confidence),
                'percentage': f"{float(confidence) * 100:.2f}%",
                'description': CLASS_DESCRIPTIONS.get(class_name, ''),
                'icon': CLASS_ICONS.get(class_name, '🌍')
            })
        
        results.sort(key=lambda x: x['confidence'], reverse=True)
        top_prediction = results[0]
        pred_index = CLASS_NAMES.index(top_prediction['class'])
        
        # Grad-CAM
        gradcam_base64, _ = generate_gradcam_base64(
            loaded_model, img_array, pil_image, pred_index=pred_index
        )
        
        return jsonify({
            'success': True,
            'predictions': results,
            'top_class': top_prediction['class'],
            'top_confidence': top_prediction['confidence'],
            'top_icon': top_prediction['icon'],
            'top_description': top_prediction['description'],
            'original_image': original_base64,
            'gradcam_image': gradcam_base64,
            'sample_url': f'/static/samples/{sample_filename}'
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Sample prediction failed: {str(e)}'}), 500


@app.route('/samples/<path:filename>')

def serve_sample(filename):
    """Serve sample satellite images."""
    return send_from_directory('static/samples', filename)


@app.route('/api/classes')
def get_classes():
    """Return available class information."""
    classes = []
    for name in CLASS_NAMES:
        classes.append({
            'name': name,
            'description': CLASS_DESCRIPTIONS.get(name, ''),
            'icon': CLASS_ICONS.get(name, '🌍')
        })
    return jsonify({'classes': classes})


@app.route('/health')
def health():
    """Health check endpoint."""
    model_exists = os.path.exists(os.path.join('models', 'eurosat_resnet50.keras'))
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'model_exists': model_exists
    })


if __name__ == '__main__':
    # Ensure required directories exist
    os.makedirs('uploads', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('static/samples', exist_ok=True)
    
    # Pre-load model on startup
    load_model_if_needed()
    
    print("\n" + "=" * 60)
    print("🛰️  Remote Sensing Image Classification — Web App")
    print("=" * 60)
    print("🌐 Open http://localhost:5000 in your browser")
    print("=" * 60 + "\n")
    
    app.run(debug=True, use_reloader=False, host='0.0.0.0', port=5000)

