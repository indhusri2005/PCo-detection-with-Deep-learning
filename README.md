# PCOS Detection Using Deep Learning with Medical Images

## Overview

This repository contains a comprehensive comparison of various deep learning architectures for detecting Polycystic Ovary Syndrome (PCOS) from medical images. The project implements and compares five different neural network approaches, ranging from classical architectures to modern transfer learning methods.

## Project Structure

```
├── CNN.ipynb              # Custom Convolutional Neural Network
├── LeNet-5.ipynb          # Classic LeNet-5 architecture
├── LSTM.ipynb             # LSTM-based approach for image classification
├── Resnet 50.ipynb        # Transfer learning with ResNet-50
├── VGG16.ipynb            # Transfer learning with VGG16
└── README.md              # Project documentation
```

## Dataset

The project uses the **PCOS Detection using Ultrasound Images** dataset from Kaggle:

- **Source**: [Kaggle Dataset - PCOS Detection using Ultrasound Images](https://www.kaggle.com/datasets/anaghachoudhari/pcos-detection-using-ultrasound-images)
- 
- **Description**: Ultrasound images for PCOS detection
- **Classes**: 
  - `normal` - Normal ovarian ultrasound images
  - `pcos` - PCOS-affected ovarian ultrasound images
- **Image Format**: PNG/JPG files
- **Preprocessing**: Images resized to 128×128 pixels
- **Split**: 80% training, 20% testing (random_state=42)

## Model Implementations

### 1. Custom CNN (`CNN.ipynb`)
**Architecture:**
- 2 Convolutional layers (32, 64 filters with 3×3 kernels)
- MaxPooling layers (2×2)
- Dense layers (64 neurons + output)
- Input: Grayscale images (128×128×1)

**Performance:**
- **Test Accuracy: 99.25%**
- Training: 10 epochs, batch size 32
- Optimizer: Adam
- Loss: Binary crossentropy

### 2. LeNet-5 (`LeNet-5.ipynb`)
**Architecture:**
- Classic LeNet-5 implementation
- Conv2D layers: 6 filters (5×5), 16 filters (5×5)
- Dense layers: 120, 84, 1 neurons
- Input: Grayscale images (128×128×1)

**Performance:**
- **Test Accuracy: 99.25%**
- Training: 4 epochs, batch size 32
- Fast convergence with excellent results

### 3. ResNet-50 Transfer Learning (`Resnet 50.ipynb`)
**Architecture:**
- Pre-trained ResNet-50 (ImageNet weights)
- Frozen base layers
- Custom top layers:
  - GlobalAveragePooling2D
  - Dense(64, relu)
  - Dense(1, sigmoid)
- Input: RGB images (128×128×3)

**Performance:**
- **Test Accuracy: 97.99%**
- Training: 10 epochs, batch size 32
- Robust feature extraction with deep residual connections

### 4. VGG16 Transfer Learning (`VGG16.ipynb`)
**Architecture:**
- Pre-trained VGG16 (ImageNet weights)
- Frozen base layers
- Custom top layers:
  - GlobalAveragePooling2D
  - Dense(64, relu)
  - Dense(1, sigmoid)
- Input: RGB images (128×128×3)

**Performance:**
- **Test Accuracy: 98.99%**
- Training: 4 epochs, batch size 32
- Excellent performance with fewer training epochs

### 5. LSTM Approach (`LSTM.ipynb`)
**Architecture:**
- Novel approach: treating images as sequences
- Image reshape: (128, 128) for LSTM input
- LSTM(64) + Dense(32, relu) + Dense(1, sigmoid)
- Input: Reshaped grayscale images

**Performance:**
- Training: 15 epochs, batch size 32
- Unique sequence-based approach to image classification

## Key Features

### Data Preprocessing
- **Image Loading**: Automated loading from organized folder structure
- **Normalization**: Pixel values scaled to [0, 1]
- **Format Conversion**: Grayscale to RGB for transfer learning models
- **Consistent Sizing**: All images resized to 128×128 pixels

### Model Training
- **Consistent Split**: Same train-test split across all models
- **Binary Classification**: Normal vs PCOS detection
- **Adam Optimizer**: Used across all implementations
- **Binary Crossentropy Loss**: Appropriate for binary classification

### Evaluation & Visualization
- **Test Accuracy Reporting**: Standardized evaluation metrics
- **Prediction Visualization**: Sample predictions with confidence scores
- **Consistent Plotting**: Matplotlib visualizations for all models

## Results Summary

| Model | Test Accuracy | Training Epochs | Key Advantages |
|-------|---------------|-----------------|----------------|
| **Custom CNN** | **99.25%** | 10 | Simple, efficient, excellent results |
| **LeNet-5** | **99.25%** | 4 | Fast convergence, classic architecture |
| **ResNet-50** | **97.99%** | 10 | Deep architecture, residual connections |
| **VGG16** | **98.99%** | 4 | Strong performance, quick training |
| **LSTM** | **98.00%**| 15 | Novel sequential approach |



## Dependencies

```python
# Core libraries
import warnings
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Deep learning
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, 
    LSTM, Reshape, GlobalAveragePooling2D, Dropout
)
from tensorflow.keras.applications import ResNet50, VGG16
from tensorflow.keras.optimizers import Adam

# Machine learning utilities
from sklearn.model_selection import train_test_split
```

## Installation & Setup

1. **Clone the repository**
2. **Install dependencies:**
   ```bash
   pip install tensorflow opencv-python matplotlib scikit-learn numpy
   ```
3. **Download dataset:**
   - Visit the [Kaggle dataset page](https://www.kaggle.com/datasets/anaghachoudhari/pcos-detection-using-ultrasound-images)
   - Download and extract the dataset
   - Organize images in `dataset/normal/` and `dataset/pcos/` folders
   - Update `DATASET_PATH` in each notebook to match your local path
4. **Run notebooks:**
   - Each notebook is self-contained and can be run independently
   - Ensure GPU support for faster training (optional)

## Usage

Each notebook follows a consistent structure:
1. **Data Loading & Preprocessing**
2. **Model Architecture Definition**
3. **Training & Validation**
4. **Evaluation & Visualization**

Simply run cells sequentially in any notebook to reproduce results.

## Medical Application

This project demonstrates the potential of AI in medical diagnosis:
- **PCOS Detection**: Automated screening from ultrasound images
- **Clinical Relevance**: PCOS affects 5-10% of women of reproductive age
- **High Accuracy**: Multiple models achieving >97% accuracy
- **Comparative Analysis**: Different approaches for robust validation
- **Transfer Learning**: Leveraging pre-trained models for medical imaging applications
- **Ultrasound Analysis**: Non-invasive imaging technique for ovarian examination

## Future Enhancements

- **Data Augmentation**: Implement image augmentation for better generalization
- **Cross-Validation**: K-fold validation for more robust evaluation
- **Ensemble Methods**: Combine multiple models for improved accuracy

