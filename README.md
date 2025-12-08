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

## Quick Start

### Using Makefile (Recommended)
```bash
# Build and run the application
make compose-up

# Or run in background
make compose-up-d

# View logs
make logs

# Stop the application
make compose-down

# Clean up everything
make clean
```

### Manual Docker Commands
```bash
# Build the image
docker build -t kelompok5-face-recognition .

# Run the container
docker run -p 7860:7860 kelompok5-face-recognition
```

### Local Development
```bash
# Install dependencies
pip install -r requirements.txt

# Run locally
make dev
# or
python app.py
```

## Available Make Commands
- `make help` - Show all available commands
- `make build` - Build Docker image
- `make compose-up` - Start with docker-compose (recommended)
- `make dev` - Run locally for development
- `make logs` - View application logs
- `make stop` - Stop running containers
- `make clean` - Clean up Docker resources
- `make test` - Test application health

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
