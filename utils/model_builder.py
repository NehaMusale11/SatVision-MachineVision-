"""
Model Builder for Remote Sensing Classification
Constructs a ResNet50-based transfer learning model for EuroSAT.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50

from utils.data_loader import NUM_CLASSES, IMG_SIZE


def build_model(num_classes=NUM_CLASSES, input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    """
    Build a ResNet50 transfer learning model.
    
    Architecture:
        ResNet50 (ImageNet, frozen) → GlobalAveragePooling2D → 
        Dropout(0.3) → Dense(256, ReLU) → Dropout(0.3) → Dense(num_classes, Softmax)
    
    Args:
        num_classes: Number of output classes
        input_shape: Input image shape
    
    Returns:
        Compiled Keras model
    """
    print("🏗️  Building ResNet50 model...")
    
    # Load pre-trained ResNet50 without top classification layer
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze all base model layers initially
    base_model.trainable = False
    
    # Build the classification head
    inputs = tf.keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs, name='eurosat_resnet50')
    
    # Compile for Phase 1 (frozen base)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"✅ Model built: {model.count_params():,} total parameters")
    trainable = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    non_trainable = sum(tf.keras.backend.count_params(w) for w in model.non_trainable_weights)
    print(f"   Trainable: {trainable:,} | Non-trainable: {non_trainable:,}")
    
    return model


def unfreeze_model(model, num_layers_to_unfreeze=20):
    """
    Unfreeze the last N layers of the base model for fine-tuning (Phase 2).
    
    Args:
        model: The compiled model
        num_layers_to_unfreeze: Number of base model layers to unfreeze from the end
    
    Returns:
        Re-compiled model with lower learning rate
    """
    print(f"🔓 Unfreezing last {num_layers_to_unfreeze} layers for fine-tuning...")
    
    # Access the base model (first layer after input)
    base_model = model.layers[1]  # ResNet50 is the second layer
    base_model.trainable = True
    
    # Freeze all except last N layers
    total_layers = len(base_model.layers)
    for layer in base_model.layers[:total_layers - num_layers_to_unfreeze]:
        layer.trainable = False
    
    # Recompile with lower learning rate for fine-tuning
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    trainable = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    print(f"✅ Fine-tuning mode: {trainable:,} trainable parameters")
    
    return model


def get_callbacks(model_save_path='models/eurosat_resnet50.keras', phase='phase1'):
    """
    Get training callbacks.
    
    Args:
        model_save_path: Path to save the best model
        phase: Training phase identifier
    
    Returns:
        List of Keras callbacks
    """
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    return callbacks


if __name__ == "__main__":
    # Quick test
    model = build_model()
    model.summary()
    
    print("\n--- After unfreezing ---")
    model = unfreeze_model(model)
