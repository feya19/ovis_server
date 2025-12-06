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

if os.path.exists(DLIB_LANDMARKS):
    shape_predictor = dlib.shape_predictor(DLIB_LANDMARKS)
else:
    print(f"[WARN] Missing {DLIB_LANDMARKS}. Will use Haar Cascade only.")
    shape_predictor = None

hog_detector = dlib.get_frontal_face_detector()
haar_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


# ---------------------------
# Retinex Functions
# ---------------------------

def retinex_single_scale(img, sigma):
    """Single-scale Retinex for illumination normalization"""
    blurred = gaussian_filter(img.astype(float) + 1.0, sigma=sigma)
    retinex = np.log10(img.astype(float) + 1.0) - np.log10(blurred)
    return retinex


def multi_scale_retinex(img_gray, scales=[15, 80, 250]):
    """Multi-scale Retinex for robust lighting normalization"""
    retinex = np.zeros_like(img_gray, dtype=float)
    for sigma in scales:
        retinex += retinex_single_scale(img_gray, sigma)
    retinex = retinex / len(scales)
    
    # Normalize to 0-255
    retinex = (retinex - retinex.min()) / (retinex.max() - retinex.min() + 1e-6)
    return (retinex * 255).astype(np.uint8)


def advanced_lighting_normalize(img_gray):
    """Combined Retinex + CLAHE for robust lighting normalization"""
    msr = multi_scale_retinex(img_gray)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(msr)
    return enhanced


# ---------------------------
# Background Removal
# ---------------------------

def remove_background_grabcut(img_bgr, face_rect):
    """Remove background using GrabCut algorithm centered on face"""
    h, w = img_bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    
    x, y, fw, fh = face_rect
    margin_x = int(fw * 0.3)
    margin_y = int(fh * 0.4)
    
    rect = (
        max(0, x - margin_x),
        max(0, y - margin_y),
        min(w - (x - margin_x), fw + 2 * margin_x),
        min(h - (y - margin_y), fh + 2 * margin_y)
    )
    
    try:
        cv2.grabCut(img_bgr, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask2 = cv2.morphologyEx(mask2, cv2.MORPH_CLOSE, kernel)
        mask2 = cv2.morphologyEx(mask2, cv2.MORPH_OPEN, kernel)
        mask2 = cv2.GaussianBlur(mask2.astype(float), (5, 5), 0)
        
        result = img_bgr * mask2[:, :, np.newaxis]
        result = np.clip(result, 0, 255).astype(np.uint8)
        return result
    except:
        return img_bgr


# ---------------------------
# Face Detection
# ---------------------------

def detect_face_multi_scale(img_bgr):
    """Multi-scale face detection with dlib HOG + Haar fallback"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Try dlib HOG detector first
    dets = hog_detector(gray, 1)
    if len(dets) > 0:
        rect = dets[0]
        face_rect = (rect.left(), rect.top(), rect.width(), rect.height())
        return face_rect
    
    # Fallback to Haar Cascade
    faces = haar_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5,
        minSize=(50, 50), flags=cv2.CASCADE_SCALE_IMAGE
    )
    
    if len(faces) == 0:
        raise ValueError("No face detected in the image")
    
    face_rect = max(faces, key=lambda r: r[2] * r[3])
    return face_rect


# ---------------------------
# Facial Landmarks
# ---------------------------

def get_facial_landmarks(img_gray, face_rect):
    """Get 68 facial landmarks using dlib"""
    if shape_predictor is None:
        return None
    
    x, y, w, h = face_rect
    rect = dlib.rectangle(x, y, x + w, y + h)
    
    try:
        shape = shape_predictor(img_gray, rect)
        landmarks = [(shape.part(i).x, shape.part(i).y) for i in range(68)]
        return np.array(landmarks)
    except:
        return None


# ---------------------------
# Face Alignment
# ---------------------------

def align_face(img_bgr, landmarks):
    """Align face based on eye positions"""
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

def crop_lower_face_enhanced(img_bgr, landmarks, include_eyes=False):
    """Enhanced lower face cropping with landmarks"""
    if landmarks is None or len(landmarks) < 68:
        h, w = img_bgr.shape[:2]
        top = int(h * 0.2) if include_eyes else int(h * 0.4)
        roi = img_bgr[top:, :]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return cv2.resize(roi_gray, ROI_SIZE, interpolation=cv2.INTER_AREA)
    
    nose_tip = landmarks[29]
    chin = landmarks[8]
    jaw_left = landmarks[3]
    jaw_right = landmarks[13]
    mouth_left = landmarks[48]
    mouth_right = landmarks[54]
    
    if include_eyes:
        eyebrow_left = landmarks[17]
        eyebrow_right = landmarks[26]
        top = int(min(eyebrow_left[1], eyebrow_right[1]) - (chin[1] - nose_tip[1]) * 0.3)
        top = max(0, top)
    else:
        top = int(nose_tip[1])
    
    left_x = jaw_left[0] * 0.6 + mouth_left[0] * 0.4
    right_x = jaw_right[0] * 0.6 + mouth_right[0] * 0.4
    
    left = int(left_x)
    right = int(right_x)
    bottom = int(chin[1])
    
    if left >= right or top >= bottom:
        h, w = img_bgr.shape[:2]
        top = int(h * 0.2) if include_eyes else int(h * 0.4)
        roi = img_bgr[top:, :]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return cv2.resize(roi_gray, ROI_SIZE, interpolation=cv2.INTER_AREA)
    
    width = right - left
    height = bottom - top
    expand_x = int(width * 0.1)
    expand_top = int(height * 0.05)
    expand_bottom = int(height * 0.08)
    
    h_img, w_img = img_bgr.shape[:2]
    left = max(0, left - expand_x)
    right = min(w_img, right + expand_x)
    top = max(0, top - expand_top)
    bottom = min(h_img, bottom + expand_bottom)
    
    roi = img_bgr[top:bottom, left:right]
    if roi.size == 0:
        h, w = img_bgr.shape[:2]
        top = int(h * 0.2) if include_eyes else int(h * 0.4)
        roi = img_bgr[top:, :]
    
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.resize(roi_gray, ROI_SIZE, interpolation=cv2.INTER_AREA)


# ---------------------------
# DWT Feature Extraction
# ---------------------------

def extract_dwt_features(roi_gray):
    """Extract DWT features from grayscale ROI"""
    import pywt
    
    arr = roi_gray.astype(np.float32) / 255.0
    coeffs = pywt.wavedec2(arr, wavelet='haar', level=DWT_DECOMPOSITION_LEVEL)
    
    LL = coeffs[0]
    
    if not USE_ALL_SUBBANDS:
        return LL.flatten()
    
    LH, HL, HH = coeffs[1]
    
    features = np.concatenate([
        LL.flatten(),
        LH.flatten(),
        HL.flatten(),
        HH.flatten()
    ])
    
    return features


# ---------------------------
# Main Preprocessing Pipeline
# ---------------------------

def preprocess_image(image):
    """Complete preprocessing pipeline (same as training)"""
    # Validate and convert image format
    if image is None:
        raise ValueError("No image provided")
    
    # Convert to numpy array if not already
    if not isinstance(image, np.ndarray):
        image = np.array(image)
    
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
    
    # Convert from RGB (Gradio) to BGR (OpenCV)
    img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # Detect face
    face_rect = detect_face_multi_scale(img_bgr)
    
    # Remove background with GrabCut
    img_no_bg = remove_background_grabcut(img_bgr, face_rect)
    
    # Convert to grayscale and normalize lighting (Retinex + CLAHE)
    gray = cv2.cvtColor(img_no_bg, cv2.COLOR_BGR2GRAY)
    gray_normalized = advanced_lighting_normalize(gray)
    
    # Get landmarks for alignment
    landmarks = get_facial_landmarks(gray_normalized, face_rect)
    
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
