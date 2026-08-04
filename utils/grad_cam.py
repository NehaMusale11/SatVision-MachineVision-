"""
Grad-CAM (Gradient-weighted Class Activation Mapping)
Generates visual explanations for model predictions on satellite imagery.
"""

import numpy as np
import tensorflow as tf
from PIL import Image
import io
import base64


def get_gradcam_heatmap(model, img_array, pred_index=None, layer_name=None):
    """
    Generate a Grad-CAM heatmap for the given image.
    
    Args:
        model: Trained Keras model
        img_array: Preprocessed image array with batch dimension (1, H, W, 3)
        pred_index: Class index to generate heatmap for (None = predicted class)
        layer_name: Name of the convolutional layer to use (None = auto-detect)
    
    Returns:
        heatmap: Numpy array of the heatmap (H, W), values in [0, 1]
    """
    # Find the last convolutional layer if not specified
    if layer_name is None:
        # Navigate into the ResNet50 base model
        base_model = None
        for layer in model.layers:
            if hasattr(layer, 'layers'):  # This is the ResNet50 functional model
                base_model = layer
                break
        
        if base_model is None:
            raise ValueError("Could not find base model in the architecture")
        
        # Find last Conv2D layer in the base model
        for layer in reversed(base_model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                layer_name = layer.name
                break
    
    # Build a model that outputs both the conv layer output and the final predictions
    # We need to trace through the nested model
    base_model = model.layers[1]  # ResNet50
    
    # Create a sub-model from the base model that outputs the target conv layer
    conv_output_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=base_model.get_layer(layer_name).output
    )
    
    # Now compute gradients
    with tf.GradientTape() as tape:
        # Get conv layer output
        inputs = tf.cast(img_array, tf.float32)
        
        # Forward pass through the full model
        predictions = model(inputs)
        
        # Also get the conv layer output separately
        conv_output = conv_output_model(inputs)
        tape.watch(conv_output)
        
        # We need to recompute predictions using conv_output
        # Instead, let's use a simpler approach with the GradientModel
        
    # Simpler approach: create a gradient model
    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[
            base_model.get_layer(layer_name).output,
            model.output
        ]
    )
    
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_output = predictions[:, pred_index]
    
    # Compute gradients of the predicted class with respect to the conv layer output
    grads = tape.gradient(class_output, conv_outputs)
    
    # Global average pooling of gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Weight the conv layer output by the pooled gradients
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # ReLU and normalize
    heatmap = tf.maximum(heatmap, 0)
    if tf.reduce_max(heatmap) != 0:
        heatmap = heatmap / tf.reduce_max(heatmap)
    
    return heatmap.numpy()


def create_gradcam_overlay(original_image, heatmap, alpha=0.4, colormap='jet'):
    """
    Overlay the Grad-CAM heatmap on the original image.
    
    Args:
        original_image: Original image as numpy array (H, W, 3) in [0, 255]
        heatmap: Grad-CAM heatmap (h, w) in [0, 1]
        alpha: Overlay transparency
        colormap: Matplotlib colormap name
    
    Returns:
        overlay: Combined image as numpy array (H, W, 3) in [0, 255]
    """
    import matplotlib.cm as cm
    
    # Resize heatmap to match original image
    heatmap_resized = np.array(
        Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
            (original_image.shape[1], original_image.shape[0]),
            Image.BILINEAR
        )
    ) / 255.0
    
    # Apply colormap
    colormap_func = cm.get_cmap(colormap)
    heatmap_colored = colormap_func(heatmap_resized)[:, :, :3]  # Remove alpha channel
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
    
    # Ensure original image is uint8
    if original_image.max() <= 1.0:
        original_image = (original_image * 255).astype(np.uint8)
    else:
        original_image = original_image.astype(np.uint8)
    
    # Create overlay
    overlay = (alpha * heatmap_colored + (1 - alpha) * original_image).astype(np.uint8)
    
    return overlay


def generate_gradcam_base64(model, img_array, original_image, pred_index=None):
    """
    Generate Grad-CAM visualization and return as base64-encoded PNG.
    
    Args:
        model: Trained Keras model
        img_array: Preprocessed image array with batch dimension
        original_image: Original image (PIL Image or numpy array)
        pred_index: Class index (None = predicted class)
    
    Returns:
        base64_string: Base64-encoded PNG of the Grad-CAM overlay
        heatmap: Raw heatmap array
    """
    # Convert PIL Image to numpy if needed
    if hasattr(original_image, 'convert'):
        original_np = np.array(original_image.convert('RGB').resize((224, 224)))
    else:
        original_np = original_image
        if original_np.shape[:2] != (224, 224):
            original_np = np.array(
                Image.fromarray(original_np.astype(np.uint8)).resize((224, 224))
            )
    
    try:
        # Generate heatmap
        heatmap = get_gradcam_heatmap(model, img_array, pred_index)
        
        # Create overlay
        overlay = create_gradcam_overlay(original_np, heatmap)
        
        # Convert to base64
        overlay_image = Image.fromarray(overlay)
        buffer = io.BytesIO()
        overlay_image.save(buffer, format='PNG')
        buffer.seek(0)
        base64_string = base64.b64encode(buffer.read()).decode('utf-8')
        
        return base64_string, heatmap
    
    except Exception as e:
        print(f"⚠️  Grad-CAM generation failed: {e}")
        # Return original image as fallback
        if original_np.max() <= 1.0:
            original_np = (original_np * 255).astype(np.uint8)
        fallback_image = Image.fromarray(original_np.astype(np.uint8))
        buffer = io.BytesIO()
        fallback_image.save(buffer, format='PNG')
        buffer.seek(0)
        base64_string = base64.b64encode(buffer.read()).decode('utf-8')
        return base64_string, np.zeros((7, 7))
