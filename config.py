"""
Configuration settings for Face Recognition Application
"""

import os

# ---------------------------
# Model Configuration
# ---------------------------
DWT_DECOMPOSITION_LEVEL = 2
ROI_SIZE = (128, 128)
USE_ALL_SUBBANDS = True
MODEL_PATH = "pipeline_notebook.pkl"
DLIB_LANDMARKS = "shape_predictor_68_face_landmarks.dat"
INCLUDE_EYES = False

# ---------------------------
# JWT Configuration
# ---------------------------
SECRET_KEY = os.getenv("SECRET_KEY", "kelompok5-face-recognition-secret-key-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# ---------------------------
# Server Configuration
# ---------------------------
MAX_MEGAPIXELS = 2.5
HOST = "0.0.0.0"
PORT = 7860
