---
title: Kelompok5
emoji: 📚
colorFrom: red
colorTo: red
sdk: docker
pinned: false
license: mit
short_description: Face Recognition with 2D DWT - PCA
---

# Face Recognition with 2D DWT - PCA - SVM

## Overview
This is a face recognition system developed by **Kelompok 5** that uses:
- **2D Discrete Wavelet Transform (DWT)** for feature extraction
- **Principal Component Analysis (PCA)** for dimensionality reduction  
- **Support Vector Machine (SVM)** for classification

## How to Use
1. Upload a photo containing a clear face
2. The system will automatically:
   - Detect the face in the image
   - Preprocess and extract features using DWT
   - Classify the face using the trained SVM model
3. View the prediction result and confidence score

## Technical Details
- Face Detection: Haar Cascade Classifier
- Feature Extraction: 2D DWT (Haar wavelet, 2 levels)
- Dimensionality Reduction: PCA
- Classifier: SVM with RBF kernel

## Files
- `app.py` - Gradio web application
- `pipeline_C5.pkl` - Trained model pipeline
- `Dockerfile` - Docker configuration for deployment
- `requirements.txt` - Python dependencies

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
