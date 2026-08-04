"""
Data Loader for EuroSAT Dataset
Downloads from Zenodo, preprocesses, and augments satellite imagery for training.
"""

import sys
import os

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import tensorflow as tf
import numpy as np
import zipfile
import urllib.request
import shutil


# EuroSAT class names (alphabetical order matching directory names)
CLASS_NAMES = [
    'AnnualCrop',
    'Forest',
    'HerbaceousVegetation',
    'Highway',
    'Industrial',
    'Pasture',
    'PermanentCrop',
    'Residential',
    'River',
    'SeaLake'
]

NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 224  # ResNet50 input size
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

# Dataset paths
DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
EUROSAT_DIR = os.path.join(DATASET_DIR, 'EuroSAT_RGB')
EUROSAT_ZIP = os.path.join(DATASET_DIR, 'EuroSAT_RGB.zip')
ZENODO_URL = 'https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1'


def download_eurosat():
    """Download the EuroSAT RGB dataset from Zenodo if not already present."""
    if os.path.isdir(EUROSAT_DIR) and len(os.listdir(EUROSAT_DIR)) >= 10:
        print("   Dataset already downloaded.")
        return EUROSAT_DIR

    os.makedirs(DATASET_DIR, exist_ok=True)

    if not os.path.exists(EUROSAT_ZIP):
        print("   Downloading EuroSAT RGB from Zenodo (~90 MB)...")
        print(f"   URL: {ZENODO_URL}")

        def _progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                pct = min(100, downloaded * 100 / total_size)
                mb = downloaded / (1024 * 1024)
                total_mb = total_size / (1024 * 1024)
                print(f"\r   [{pct:5.1f}%] {mb:.1f} / {total_mb:.1f} MB", end='', flush=True)

        urllib.request.urlretrieve(ZENODO_URL, EUROSAT_ZIP, reporthook=_progress)
        print("\n   Download complete!")
    else:
        print("   ZIP already exists, skipping download.")

    # Extract
    print("   Extracting dataset...")
    with zipfile.ZipFile(EUROSAT_ZIP, 'r') as zf:
        zf.extractall(DATASET_DIR)
    print("   Extraction complete!")

    # The zip extracts to EuroSAT_RGB/ or EuroSAT/ — find the actual directory
    # Check common extraction paths
    possible_dirs = [
        os.path.join(DATASET_DIR, 'EuroSAT_RGB'),
        os.path.join(DATASET_DIR, 'EuroSAT'),
        os.path.join(DATASET_DIR, '2750'),
    ]
    for d in possible_dirs:
        if os.path.isdir(d) and any(
            os.path.isdir(os.path.join(d, c)) for c in CLASS_NAMES
        ):
            if d != EUROSAT_DIR:
                shutil.move(d, EUROSAT_DIR)
            return EUROSAT_DIR

    # If none matched, list what was extracted and try the first subdirectory
    extracted = os.listdir(DATASET_DIR)
    for item in extracted:
        item_path = os.path.join(DATASET_DIR, item)
        if os.path.isdir(item_path) and item not in ('__MACOSX',):
            sub_items = os.listdir(item_path)
            if any(s in CLASS_NAMES for s in sub_items):
                if item_path != EUROSAT_DIR:
                    shutil.move(item_path, EUROSAT_DIR)
                return EUROSAT_DIR

    raise FileNotFoundError(
        f"Could not find EuroSAT class directories after extraction. "
        f"Contents of {DATASET_DIR}: {extracted}"
    )


def load_eurosat_dataset():
    """
    Load and prepare the EuroSAT RGB dataset.

    Returns:
        train_ds, val_ds, test_ds: tf.data.Dataset objects
        info: dict with dataset metadata
    """
    print("=" * 60)
    print("Loading EuroSAT RGB Dataset...")
    print("=" * 60)

    # Download if needed
    data_dir = download_eurosat()

    # Count images
    total_images = sum(
        len(files)
        for _, _, files in os.walk(data_dir)
        if files
    )
    print(f"   Total images: {total_images}")
    print(f"   Classes: {NUM_CLASSES}")
    print(f"   Image size: 64x64 -> will resize to {IMG_SIZE}x{IMG_SIZE}")

    # Use Keras utility to create datasets from directory structure
    # 80% train, 10% val, 10% test
    # First create train+val (90%) and test (10%)
    train_val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='categorical',
        class_names=CLASS_NAMES,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=42,
        validation_split=0.1,
        subset='training'
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='categorical',
        class_names=CLASS_NAMES,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=42,
        validation_split=0.1,
        subset='validation'
    )

    # Further split train_val into train (88.9% of 90% ~ 80% total) and val (11.1% of 90% ~ 10% total)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='categorical',
        class_names=CLASS_NAMES,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=42,
        validation_split=0.2,  # 20% of total for val+test
        subset='training'
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='categorical',
        class_names=CLASS_NAMES,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=42,
        validation_split=0.2,
        subset='validation'
    )

    # Apply preprocessing: normalize with ResNet50 preprocessing
    def preprocess(images, labels):
        images = tf.keras.applications.resnet50.preprocess_input(images)
        return images, labels

    # Data augmentation for training
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomBrightness(0.2),
        tf.keras.layers.RandomContrast(0.2),
    ])

    def augment_and_preprocess(images, labels):
        images = data_augmentation(images, training=True)
        images = tf.keras.applications.resnet50.preprocess_input(images)
        return images, labels

    train_ds = (train_ds
                .map(augment_and_preprocess, num_parallel_calls=AUTOTUNE)
                .prefetch(AUTOTUNE))

    val_ds = (val_ds
              .map(preprocess, num_parallel_calls=AUTOTUNE)
              .prefetch(AUTOTUNE))

    test_ds = (test_ds
               .map(preprocess, num_parallel_calls=AUTOTUNE)
               .prefetch(AUTOTUNE))

    print("   Dataset preprocessing complete!")
    print("=" * 60)

    info = {
        'total_images': total_images,
        'num_classes': NUM_CLASSES,
        'class_names': CLASS_NAMES,
        'img_size': IMG_SIZE
    }

    return train_ds, val_ds, test_ds, info


def preprocess_single_image(image_path_or_array, target_size=(IMG_SIZE, IMG_SIZE)):
    """
    Preprocess a single image for inference.

    Args:
        image_path_or_array: File path (str) or numpy array
        target_size: Tuple of (height, width)

    Returns:
        Preprocessed image as numpy array with batch dimension
    """
    if isinstance(image_path_or_array, str):
        img = tf.keras.utils.load_img(image_path_or_array, target_size=target_size)
        img_array = tf.keras.utils.img_to_array(img)
    elif isinstance(image_path_or_array, np.ndarray):
        img_array = tf.image.resize(image_path_or_array, target_size).numpy()
    else:
        # Assume PIL Image
        image_path_or_array = image_path_or_array.resize(target_size)
        img_array = tf.keras.utils.img_to_array(image_path_or_array)

    # Apply ResNet50 preprocessing
    img_array = tf.keras.applications.resnet50.preprocess_input(img_array)

    # Add batch dimension
    return np.expand_dims(img_array, axis=0)


if __name__ == "__main__":
    # Quick test
    train_ds, val_ds, test_ds, info = load_eurosat_dataset()

    for images, labels in train_ds.take(1):
        print(f"Batch shape: {images.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Image range: [{images.numpy().min():.2f}, {images.numpy().max():.2f}]")
