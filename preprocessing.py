"""
Image Preprocessing Module
Contains all preprocessing functions for face recognition
"""

import cv2
import dlib
import numpy as np
from scipy.ndimage import gaussian_filter

from config import DWT_DECOMPOSITION_LEVEL, ROI_SIZE, USE_ALL_SUBBANDS, DLIB_LANDMARKS, INCLUDE_EYES

# ---------------------------
# Initialize detectors
# ---------------------------
import os
from pathlib import Path
import pywt
import joblib

SHAPE_PREDICTOR_PATH = Path(DLIB_LANDMARKS)

if SHAPE_PREDICTOR_PATH.exists():
    shape_predictor = dlib.shape_predictor(str(SHAPE_PREDICTOR_PATH))
else:
    shape_predictor = None
    print("[WARN] shape_predictor_68_face_landmarks.dat tidak ditemukan. Akan memakai Haar Cascade saja.")

hog_detector = dlib.get_frontal_face_detector()
haar_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


# ---------------------------
# Retinex Functions
# ---------------------------

def retinex_single_scale(img: np.ndarray, sigma: float) -> np.ndarray:
    """Single-scale Retinex untuk normalisasi iluminasi."""
    blurred = cv2.GaussianBlur(img.astype(np.float32) + 1.0, (0, 0), sigma)
    return np.log10(img.astype(np.float32) + 1.0) - np.log10(blurred)


def multi_scale_retinex(img_gray: np.ndarray, scales=(15, 80, 250)) -> np.ndarray:
    """Multi-scale Retinex (MSR) untuk lighting yang lebih stabil."""
    retinex = np.zeros_like(img_gray, dtype=np.float32)
    for sigma in scales:
        retinex += retinex_single_scale(img_gray, sigma)
    retinex /= float(len(scales))
    retinex = (retinex - retinex.min()) / (retinex.max() - retinex.min() + 1e-6)
    return (retinex * 255).astype(np.uint8)


def advanced_lighting_normalize(img_gray: np.ndarray) -> np.ndarray:
    """MSR + CLAHE untuk menormalkan pencahayaan wajah."""
    msr = multi_scale_retinex(img_gray)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return clahe.apply(msr)


# ---------------------------
# Background Removal
# ---------------------------

def remove_background_grabcut(img_bgr: np.ndarray, face_rect, landmarks=None) -> np.ndarray:
    """Hilangkan latar belakang di luar wajah untuk fokus pada fitur penting."""
    h, w = img_bgr.shape[:2]
    if landmarks is not None and len(landmarks) >= 68:
        mask = np.zeros((h, w), np.uint8)
        face_contour = landmarks[0:17].copy()
        eyebrow_left = landmarks[19]
        eyebrow_right = landmarks[24]
        face_width = np.linalg.norm(landmarks[16] - landmarks[0])
        forehead_height = face_width * 0.6
        forehead_points = []
        for i in range(5):
            t = i / 4.0
            x = int(eyebrow_left[0] * (1 - t) + eyebrow_right[0] * t)
            y = int(min(eyebrow_left[1], eyebrow_right[1]) - forehead_height * np.sin(t * np.pi))
            forehead_points.append([x, y])
        face_outline = np.vstack([face_contour, np.array(forehead_points[::-1])]).astype(np.int32)
        hull = cv2.convexHull(face_outline)
        cv2.fillConvexPoly(mask, hull, 255)
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        mask_float = mask.astype(np.float32) / 255.0
        return (img_bgr * mask_float[:, :, None]).astype(np.uint8)

    x, y, fw, fh = face_rect
    margin_x = int(fw * 0.3)
    margin_y = int(fh * 0.4)
    rect = (
        max(0, x - margin_x),
        max(0, y - margin_y),
        min(w - (x - margin_x), fw + 2 * margin_x),
        min(h - (y - margin_y), fh + 2 * margin_y),
    )
    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img_bgr, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask2 = cv2.morphologyEx(mask2, cv2.MORPH_CLOSE, kernel)
        mask2 = cv2.morphologyEx(mask2, cv2.MORPH_OPEN, kernel)
        mask2 = cv2.GaussianBlur(mask2.astype(np.float32), (5, 5), 0)
        return (img_bgr * mask2[:, :, None]).astype(np.uint8)
    except Exception:
        return img_bgr


# ---------------------------
# Face Detection
# ---------------------------

def detect_face_multi_scale(img_bgr: np.ndarray):
    """Gabungkan deteksi HOG dlib dan Haar cascade."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dets = hog_detector(gray, 1)
    if len(dets) > 0:
        rect = dets[0]
        return (rect.left(), rect.top(), rect.width(), rect.height()), 1.0
    faces = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    if len(faces) == 0:
        raise ValueError("Tidak ada wajah terdeteksi")
    face_rect = max(faces, key=lambda r: r[2] * r[3])
    return face_rect, 0.8


# ---------------------------
# Facial Landmarks
# ---------------------------

def get_facial_landmarks(img_gray: np.ndarray, face_rect):
    """Ambil 68 landmark wajah jika shape predictor tersedia."""
    if shape_predictor is None:
        return None
    x, y, w, h = face_rect
    rect = dlib.rectangle(int(x), int(y), int(x + w), int(y + h))
    try:
        shape = shape_predictor(img_gray, rect)
        return np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)])
    except Exception:
        return None


# ---------------------------
# Face Alignment
# ---------------------------

def align_face(img_bgr: np.ndarray, landmarks):
    """Rotasi wajah agar kedua mata sejajar."""
    if landmarks is None or len(landmarks) < 48:
        return img_bgr, 0.0
    left_eye = np.mean(landmarks[36:42], axis=0)
    right_eye = np.mean(landmarks[42:48], axis=0)
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    angle = np.degrees(np.arctan2(dy, dx))
    h, w = img_bgr.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    aligned = cv2.warpAffine(img_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return aligned, angle


# ---------------------------
# Face Cropping
# ---------------------------

def crop_lower_face_enhanced(img_bgr: np.ndarray, landmarks, include_eyes=False) -> np.ndarray:
    """Potong ROI wajah (bisa termasuk mata) dengan padding aman."""
    if landmarks is None or len(landmarks) < 68:
        h, w = img_bgr.shape[:2]
        top = int(h * 0.2) if include_eyes else int(h * 0.4)
        roi = img_bgr[top:, :]
        return cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), ROI_SIZE, interpolation=cv2.INTER_AREA)
    jaw_points = landmarks[0:17]
    left_x = int(np.min(jaw_points[:, 0]))
    right_x = int(np.max(jaw_points[:, 0]))
    if include_eyes:
        top_y = int(np.min(landmarks[17:27, 1]))
    else:
        top_y = int(landmarks[29][1])
    bottom_y = int(landmarks[8][1])
    width = right_x - left_x
    height = bottom_y - top_y
    padding_x = int(width * 0.01)
    padding_y = int(height * 0.05)
    h_img, w_img = img_bgr.shape[:2]
    left = max(0, left_x - padding_x)
    right = min(w_img, right_x + padding_x)
    top = max(0, top_y - padding_y)
    bottom = min(h_img, bottom_y + padding_y)
    if left >= right or top >= bottom:
        h, w = img_bgr.shape[:2]
        top = int(h * 0.2) if include_eyes else int(h * 0.4)
        roi = img_bgr[top:, :]
        return cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), ROI_SIZE, interpolation=cv2.INTER_AREA)
    roi = img_bgr[top:bottom, left:right]
    if roi.size == 0:
        h, w = img_bgr.shape[:2]
        top = int(h * 0.2) if include_eyes else int(h * 0.4)
        roi = img_bgr[top:, :]
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    return cv2.resize(roi_gray, ROI_SIZE, interpolation=cv2.INTER_AREA)


# ---------------------------
# DWT Feature Extraction
# ---------------------------

def extract_dwt_features(roi_gray: np.ndarray, dwt_level=DWT_DECOMPOSITION_LEVEL, wavelet="haar", use_all_subbands=USE_ALL_SUBBANDS) -> np.ndarray:
    """Ekstraksi fitur DWT (semua subband dari semua level)."""
    arr = roi_gray.astype(np.float32) / 255.0
    coeffs = pywt.wavedec2(arr, wavelet=wavelet, level=dwt_level)
    all_coeffs = []
    for coeff in coeffs:
        if isinstance(coeff, tuple):
            all_coeffs.extend(coeff)
        else:
            all_coeffs.append(coeff)
    return np.concatenate([c.flatten() for c in all_coeffs])


# ---------------------------
# Main Preprocessing Pipeline (for deployment)
# ---------------------------

def preprocess_image(image):
    """
    Complete preprocessing pipeline for deployment (same as training but without augmentation)
    
    Args:
        image: numpy array (RGB format from Gradio/API)
    
    Returns:
        features: DWT feature vector
        roi: Processed face ROI
    """
    # Validate and convert image format
    if image is None:
        raise ValueError("No image provided")
    
    # Convert to numpy array if not already
    if not isinstance(image, np.ndarray):
        image = np.array(image)
    
    # Check image size (limit to 5.6 megapixels)
    MAX_MEGAPIXELS = 2.4
    if len(image.shape) >= 2:
        height, width = image.shape[:2]
        megapixels = (height * width) / 1_000_000
        
        if megapixels > MAX_MEGAPIXELS:
            scale = np.sqrt(MAX_MEGAPIXELS / megapixels)
            new_width = int(width * scale)
            new_height = int(height * scale)
            
            print(f"[INFO] Image too large ({megapixels:.1f}MP). Resizing from {width}x{height} to {new_width}x{new_height}")
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    
    # Handle different image formats
    if image.dtype != np.uint8:
        if image.dtype in [np.float32, np.float64]:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
    
    # Handle different channel configurations
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif len(image.shape) == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        elif image.shape[2] != 3:
            raise ValueError(f"Unsupported number of channels: {image.shape[2]}")
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    
    # Ensure contiguous array
    if not image.flags['C_CONTIGUOUS']:
        image = np.ascontiguousarray(image)
    
    # Convert from RGB (Gradio) to BGR (OpenCV)
    img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # Detect face
    face_rect, confidence = detect_face_multi_scale(img_bgr)
    
    # Get landmarks from initial grayscale
    gray_initial = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    landmarks = get_facial_landmarks(gray_initial, face_rect)
    
    # Remove background using landmark-based masking (on BGR)
    bg_removed = remove_background_grabcut(img_bgr, face_rect, landmarks)
    
    # Convert to grayscale AFTER background removal (same as detailed_preprocess)
    gray_bg_removed = cv2.cvtColor(bg_removed, cv2.COLOR_BGR2GRAY)
    
    # Normalize lighting on gray_bg_removed (same as detailed_preprocess)
    gray_normalized = advanced_lighting_normalize(gray_bg_removed)
    
    # Convert back to BGR for alignment
    img_processed = cv2.cvtColor(gray_normalized, cv2.COLOR_GRAY2BGR)
    
    # Align face based on eye positions
    img_aligned, angle = align_face(img_processed, landmarks)
    
    # Update landmarks after rotation
    if landmarks is not None and angle != 0:
        h, w = img_processed.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        landmarks_homog = np.hstack([landmarks, np.ones((landmarks.shape[0], 1))])
        landmarks = (M @ landmarks_homog.T).T
    
    # Crop face ROI using landmarks
    roi = crop_lower_face_enhanced(img_aligned, landmarks, include_eyes=INCLUDE_EYES)
    
    # Extract DWT features
    features = extract_dwt_features(roi)
    
    return features, roi
