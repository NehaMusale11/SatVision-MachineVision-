"""
Evaluation Pipeline for Remote Sensing Image Classification
Generates confusion matrix, classification report, and sample predictions.
"""

import os
import sys
import numpy as np

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from utils.data_loader import load_eurosat_dataset, CLASS_NAMES, NUM_CLASSES


def plot_confusion_matrix(y_true, y_pred, class_names, save_dir='outputs'):
    """Generate and save a beautiful confusion matrix heatmap."""
    os.makedirs(save_dir, exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle('Confusion Matrix — EuroSAT Classification', fontsize=16, fontweight='bold')
    
    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax1)
    ax1.set_xlabel('Predicted', fontsize=12)
    ax1.set_ylabel('True', fontsize=12)
    ax1.set_title('Raw Counts', fontsize=13)
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right')
    
    # Normalized
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='YlOrRd',
                xticklabels=class_names, yticklabels=class_names, ax=ax2)
    ax2.set_xlabel('Predicted', fontsize=12)
    ax2.set_ylabel('True', fontsize=12)
    ax2.set_title('Normalized', fontsize=13)
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'confusion_matrix.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Confusion matrix saved to {save_path}")
    
    return cm


def plot_per_class_accuracy(y_true, y_pred, class_names, save_dir='outputs'):
    """Generate a bar chart of per-class accuracy."""
    os.makedirs(save_dir, exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(class_names)))
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(class_names, per_class_acc, color=colors, edgecolor='white', linewidth=0.5)
    
    # Add value labels on bars
    for bar, acc in zip(bars, per_class_acc):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{acc:.1%}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    ax.set_xlabel('Land-Use Class', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Per-Class Classification Accuracy', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'per_class_accuracy.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Per-class accuracy saved to {save_path}")


def plot_sample_predictions(model, test_ds, class_names, save_dir='outputs', num_samples=16):
    """Generate a grid of sample predictions with true vs predicted labels."""
    os.makedirs(save_dir, exist_ok=True)
    
    # Get a batch of test images
    images_list = []
    labels_list = []
    
    for images, labels in test_ds.take(2):
        images_list.append(images.numpy())
        labels_list.append(labels.numpy())
    
    all_images = np.concatenate(images_list, axis=0)[:num_samples]
    all_labels = np.concatenate(labels_list, axis=0)[:num_samples]
    
    # Get predictions
    predictions = model.predict(all_images, verbose=0)
    pred_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(all_labels, axis=1)
    
    # Undo ResNet50 preprocessing for display
    display_images = all_images.copy()
    # Reverse caffe preprocessing: add mean, convert BGR to RGB
    display_images[..., 0] += 103.939
    display_images[..., 1] += 116.779
    display_images[..., 2] += 123.68
    display_images = display_images[..., ::-1]  # BGR to RGB
    display_images = np.clip(display_images / 255.0, 0, 1)
    
    # Plot grid
    cols = 4
    rows = num_samples // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 4))
    fig.suptitle('Sample Predictions — EuroSAT', fontsize=16, fontweight='bold')
    
    for idx, ax in enumerate(axes.flat):
        if idx >= num_samples:
            ax.axis('off')
            continue
        
        ax.imshow(display_images[idx])
        true_label = class_names[true_classes[idx]]
        pred_label = class_names[pred_classes[idx]]
        confidence = predictions[idx][pred_classes[idx]] * 100
        
        is_correct = true_classes[idx] == pred_classes[idx]
        color = '#2ecc71' if is_correct else '#e74c3c'
        symbol = '✓' if is_correct else '✗'
        
        ax.set_title(f'{symbol} True: {true_label}\nPred: {pred_label} ({confidence:.1f}%)',
                     fontsize=9, color=color, fontweight='bold')
        ax.axis('off')
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'sample_predictions.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Sample predictions saved to {save_path}")


def main():
    """Main evaluation pipeline."""
    print("=" * 60)
    print("🛰️  REMOTE SENSING IMAGE CLASSIFICATION")
    print("   Evaluation Pipeline")
    print("=" * 60)
    
    model_path = os.path.join('models', 'eurosat_resnet50.keras')
    
    if not os.path.exists(model_path):
        print("❌ No trained model found!")
        print("   Run 'python train_model.py' first to train the model.")
        sys.exit(1)
    
    # Load model
    print("📦 Loading trained model...")
    model = tf.keras.models.load_model(model_path)
    print("✅ Model loaded successfully")
    
    # Load test data
    _, _, test_ds, _ = load_eurosat_dataset()
    
    # Get all predictions
    print("\n🔍 Running predictions on test set...")
    y_true = []
    y_pred = []
    
    for images, labels in test_ds:
        predictions = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(predictions, axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Overall accuracy
    accuracy = np.mean(y_true == y_pred)
    print(f"\n🎯 Overall Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Classification report
    print("\n📋 Classification Report:")
    print("=" * 60)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
    print(report)
    
    # Save report to file
    os.makedirs('outputs', exist_ok=True)
    with open(os.path.join('outputs', 'classification_report.txt'), 'w') as f:
        f.write(f"Overall Test Accuracy: {accuracy:.4f}\n\n")
        f.write(report)
    print("📄 Classification report saved to outputs/classification_report.txt")
    
    # Generate visualizations
    print("\n📊 Generating visualizations...")
    plot_confusion_matrix(y_true, y_pred, CLASS_NAMES)
    plot_per_class_accuracy(y_true, y_pred, CLASS_NAMES)
    plot_sample_predictions(model, test_ds, CLASS_NAMES)
    
    print("\n" + "=" * 60)
    print("🎉 EVALUATION COMPLETE!")
    print("   All plots saved to outputs/")
    print("   Run 'python app.py' to launch the web app")
    print("=" * 60)


if __name__ == "__main__":
    main()
