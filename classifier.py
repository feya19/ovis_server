"""
Classifier Module
Handles model loading and classification logic
"""

import time
import base64
import cv2
import numpy as np
import joblib

from config import MODEL_PATH
from preprocessing import preprocess_image, shape_predictor

# ---------------------------
# API Statistics
# ---------------------------
from datetime import datetime

api_stats = {
    "total_requests": 0,
    "successful_predictions": 0,
    "failed_predictions": 0,
    "start_time": datetime.utcnow().isoformat()
}


# ---------------------------
# Model Loading
# ---------------------------

def load_model():
    """Load the trained pipeline"""
    data = joblib.load(MODEL_PATH)
    return data["pipeline"], data.get("metadata", {})


# Load model at startup
print("Loading model...")
pipeline, metadata = load_model()
print(f"Model loaded successfully!")
print(f"Training accuracy: {metadata.get('holdout_acc', 0)*100:.2f}%")


# ---------------------------
# Classification Functions
# ---------------------------

def classify_image_core(image: np.ndarray) -> dict:
    """Core classification logic used by both Gradio and FastAPI"""
    start_time = time.time()
    
    api_stats["total_requests"] += 1
    
    try:
        # Preprocess image
        features, roi = preprocess_image(image)
        
        # Get pipeline components
        scaler = pipeline.named_steps["scaler"]
        pca = pipeline.named_steps["pca"]
        svc = pipeline.named_steps["svc"]
        
        # Transform features
        feat_scaled = scaler.transform([features])
        feat_pca = pca.transform(feat_scaled)
        
        # Predict
        prediction = svc.predict(feat_pca)[0]
        probabilities = svc.predict_proba(feat_pca)[0]
        
        # Get all class probabilities
        classes = svc.classes_
        prob_dict = {str(cls): round(float(prob), 4) for cls, prob in zip(classes, probabilities)}
        
        processing_time = (time.time() - start_time) * 1000
        api_stats["successful_predictions"] += 1
        
        return {
            "success": True,
            "prediction": str(prediction),
            "confidence": round(float(probabilities.max()), 4),
            "probabilities": prob_dict,
            "processing_time_ms": round(processing_time, 2)
        }
        
    except ValueError as e:
        api_stats["failed_predictions"] += 1
        return {"success": False, "error": str(e)}
    except Exception as e:
        api_stats["failed_predictions"] += 1
        return {"success": False, "error": f"Processing error: {str(e)}"}


def decode_base64_image(base64_string: str) -> np.ndarray:
    """Decode base64 string to numpy array"""
    # Remove data URL prefix if present
    if "," in base64_string:
        base64_string = base64_string.split(",")[1]
    
    # Decode base64
    image_data = base64.b64decode(base64_string)
    
    # Convert to numpy array
    nparr = np.frombuffer(image_data, np.uint8)
    
    # Decode image
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise ValueError("Failed to decode image from base64")
    
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    return img_rgb


def get_model_info() -> dict:
    """Get model metadata"""
    from config import DWT_DECOMPOSITION_LEVEL, ROI_SIZE, USE_ALL_SUBBANDS
    
    return {
        "model_path": MODEL_PATH,
        "training_accuracy": metadata.get('holdout_acc', 0),
        "dwt_level": DWT_DECOMPOSITION_LEVEL,
        "roi_size": ROI_SIZE,
        "use_all_subbands": USE_ALL_SUBBANDS,
        "classes": list(pipeline.named_steps["svc"].classes_) if pipeline else []
    }


def get_api_stats() -> dict:
    """Get API statistics"""
    return {
        "total_requests": api_stats["total_requests"],
        "successful_predictions": api_stats["successful_predictions"],
        "failed_predictions": api_stats["failed_predictions"],
        "success_rate": round(
            api_stats["successful_predictions"] / max(api_stats["total_requests"], 1) * 100, 2
        ),
        "start_time": api_stats["start_time"],
        "uptime_seconds": (datetime.utcnow() - datetime.fromisoformat(api_stats["start_time"])).total_seconds()
    }


def is_model_loaded() -> bool:
    """Check if model is loaded"""
    return pipeline is not None


def is_landmarks_loaded() -> bool:
    """Check if dlib landmarks predictor is loaded"""
    return shape_predictor is not None
