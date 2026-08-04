"""
Training Pipeline for Remote Sensing Image Classification
Two-phase transfer learning with ResNet50 on EuroSAT dataset.
"""

import os
import sys
import json

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import tensorflow as tf

from utils.data_loader import load_eurosat_dataset
from utils.model_builder import build_model, unfreeze_model, get_callbacks


def plot_training_history(history1, history2, save_dir='outputs'):
    """Plot and save training metrics for both phases."""
    os.makedirs(save_dir, exist_ok=True)
    
    # Combine histories
    acc = history1.history['accuracy'] + history2.history['accuracy']
    val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
    loss = history1.history['loss'] + history2.history['loss']
    val_loss = history1.history['val_loss'] + history2.history['val_loss']
    
    epochs = range(1, len(acc) + 1)
    phase1_end = len(history1.history['accuracy'])
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Training History — ResNet50 on EuroSAT', fontsize=14, fontweight='bold')
    
    # Accuracy plot
    ax1.plot(epochs, acc, 'b-', label='Train Accuracy', linewidth=2)
    ax1.plot(epochs, val_acc, 'r-', label='Val Accuracy', linewidth=2)
    ax1.axvline(x=phase1_end, color='gray', linestyle='--', alpha=0.7, label='Fine-tuning start')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Loss plot
    ax2.plot(epochs, loss, 'b-', label='Train Loss', linewidth=2)
    ax2.plot(epochs, val_loss, 'r-', label='Val Loss', linewidth=2)
    ax2.axvline(x=phase1_end, color='gray', linestyle='--', alpha=0.7, label='Fine-tuning start')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Model Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'training_history.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Training history saved to {save_path}")


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("🛰️  REMOTE SENSING IMAGE CLASSIFICATION")
    print("   Training Pipeline — ResNet50 on EuroSAT")
    print("=" * 60)
    
    # Check GPU availability
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"🎮 GPU detected: {gpus[0].name}")
        # Enable memory growth to avoid OOM
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("⚠️  No GPU detected — training will use CPU (slower)")
    
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    
    # =====================================================
    # Step 1: Load Dataset
    # =====================================================
    train_ds, val_ds, test_ds, info = load_eurosat_dataset()
    
    # =====================================================
    # Step 2: Build Model
    # =====================================================
    model = build_model()
    model_save_path = os.path.join('models', 'eurosat_resnet50.keras')
    
    # =====================================================
    # Step 3: Phase 1 — Train classification head only
    # =====================================================
    print("\n" + "=" * 60)
    print("📈 PHASE 1: Training classification head (base frozen)")
    print("=" * 60)
    
    callbacks_p1 = get_callbacks(model_save_path, phase='phase1')
    
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=callbacks_p1,
        verbose=1
    )
    
    phase1_val_acc = max(history1.history['val_accuracy'])
    print(f"\n✅ Phase 1 complete — Best val accuracy: {phase1_val_acc:.4f}")
    
    # =====================================================
    # Step 4: Phase 2 — Fine-tune last 20 layers
    # =====================================================
    print("\n" + "=" * 60)
    print("📈 PHASE 2: Fine-tuning last 20 ResNet layers")
    print("=" * 60)
    
    model = unfreeze_model(model, num_layers_to_unfreeze=20)
    callbacks_p2 = get_callbacks(model_save_path, phase='phase2')
    
    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=callbacks_p2,
        verbose=1
    )
    
    phase2_val_acc = max(history2.history['val_accuracy'])
    print(f"\n✅ Phase 2 complete — Best val accuracy: {phase2_val_acc:.4f}")
    
    # =====================================================
    # Step 5: Evaluate on test set
    # =====================================================
    print("\n" + "=" * 60)
    print("🧪 Evaluating on test set...")
    print("=" * 60)
    
    # Load best model
    best_model = tf.keras.models.load_model(model_save_path)
    test_loss, test_acc = best_model.evaluate(test_ds, verbose=1)
    print(f"\n🎯 Test Accuracy: {test_acc:.4f}")
    print(f"📉 Test Loss: {test_loss:.4f}")
    
    # =====================================================
    # Step 6: Save training history plot
    # =====================================================
    plot_training_history(history1, history2)
    
    # Save metrics summary
    metrics = {
        'phase1_best_val_accuracy': float(phase1_val_acc),
        'phase2_best_val_accuracy': float(phase2_val_acc),
        'test_accuracy': float(test_acc),
        'test_loss': float(test_loss),
        'total_epochs': len(history1.history['accuracy']) + len(history2.history['accuracy'])
    }
    
    with open(os.path.join('outputs', 'training_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print("\n" + "=" * 60)
    print("🎉 TRAINING COMPLETE!")
    print(f"   Model saved to: {model_save_path}")
    print(f"   Test Accuracy: {test_acc:.4f}")
    print(f"   Run 'python evaluate_model.py' for detailed evaluation")
    print(f"   Run 'python app.py' to launch the web app")
    print("=" * 60)


if __name__ == "__main__":
    main()
