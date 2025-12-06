#!/usr/bin/env python3
"""
Enhanced Face Recognition System with 3D-like Augmentation
===========================================================

Key Improvements:
1. Advanced background removal (GrabCut + morphological operations)
2. 3D-like pose augmentation using perspective transforms
3. Robust lighting normalization (Retinex-based + adaptive histogram equalization)
4. Multi-scale face detection with quality filtering
5. Enhanced preprocessing pipeline
6. Maintains original DWT->PCA->SVM architecture

Usage:
    Train with augmentation:
        python claude_optimized.py --mode train --dataset dataset --augment
    Train without augmentation:
        python claude_optimized.py --mode train --dataset dataset
    Test:
        python claude_optimized.py --mode test --images img1.jpg img2.jpg
    Preview augmentations:
        python claude_optimized.py --mode preview --preview img.jpg --include-eyes
"""

import os
import argparse
from datetime import datetime
import cv2
import dlib
import numpy as np
import pywt
import joblib
import h5py
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split, learning_curve, cross_val_score
from sklearn.metrics import accuracy_score
from numpy.linalg import norm
from scipy.ndimage import gaussian_filter

# ---------------------------
# Configuration
# ---------------------------
DWT_DECOMPOSITION_LEVEL = 2
ROI_SIZE = (128, 128)
USE_ALL_SUBBANDS = True 
MODEL_DIR = "models"
PICKLE_FN = os.path.join(MODEL_DIR, "pipeline.pkl")
H5_FN = os.path.join(MODEL_DIR, "pipeline.h5")

DLIB_LANDMARKS = "shape_predictor_68_face_landmarks.dat"
INCLUDE_EYES = False  # Set to True to include eyes in face cropping

os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------------------
# Initialize detectors
# ---------------------------
if not os.path.exists(DLIB_LANDMARKS):
    print(f"[WARN] Missing {DLIB_LANDMARKS}. Will use Haar Cascade only.")
    shape_predictor = None
else:
    shape_predictor = dlib.shape_predictor(DLIB_LANDMARKS)

hog_detector = dlib.get_frontal_face_detector()
haar_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ---------------------------
# Advanced Preprocessing Functions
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
    # Multi-scale Retinex
    msr = multi_scale_retinex(img_gray)
    
    # Adaptive CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(msr)
    
    return enhanced

def remove_background_grabcut(img_bgr, face_rect, landmarks=None):
    """Remove background outside facial landmarks, preserving all details inside
    
    Args:
        img_bgr: Input BGR image
        face_rect: Face bounding box (x, y, w, h)
        landmarks: Optional 68-point facial landmarks for precise masking
    
    Returns:
        Image with background removed, all facial details preserved
    """
    h, w = img_bgr.shape[:2]
    
    # If landmarks available, create precise face mask
    if landmarks is not None and len(landmarks) >= 68:
        # Create binary mask from facial landmarks
        mask = np.zeros((h, w), np.uint8)
        
        # Use face contour points (0-16: jawline) + forehead estimation
        face_contour = landmarks[0:17].copy()  # Jawline
        
        # Add forehead points (estimated from face width and eyebrows)
        eyebrow_left = landmarks[19]  # Left eyebrow
        eyebrow_right = landmarks[24]  # Right eyebrow
        face_width = np.linalg.norm(landmarks[16] - landmarks[0])
        forehead_height = face_width * 0.6  # Approximate forehead height
        
        # Create forehead arc
        forehead_points = []
        for i in range(5):
            t = i / 4.0  # 0 to 1
            x = int(eyebrow_left[0] * (1 - t) + eyebrow_right[0] * t)
            y = int(min(eyebrow_left[1], eyebrow_right[1]) - forehead_height * np.sin(t * np.pi))
            forehead_points.append([x, y])
        
        # Combine jawline with forehead
        face_outline = np.vstack([
            face_contour,
            np.array(forehead_points[::-1])  # Reverse for proper contour
        ]).astype(np.int32)
        
        # Create mask with convex hull - everything inside is kept
        hull = cv2.convexHull(face_outline)
        cv2.fillConvexPoly(mask, hull, 255)
        
        # Expand slightly for safety margin to not cut facial features
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.dilate(mask, kernel, iterations=1)
        
        # Smooth the edges
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        
        # Apply mask - keep everything inside, remove outside
        mask_float = mask.astype(float) / 255.0
        result = img_bgr * mask_float[:, :, np.newaxis]
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        return result
    else:
        # Fallback to rectangle-based approach with GrabCut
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
            
            # Morphological operations to refine mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            mask2 = cv2.morphologyEx(mask2, cv2.MORPH_CLOSE, kernel)
            mask2 = cv2.morphologyEx(mask2, cv2.MORPH_OPEN, kernel)
            
            # Apply Gaussian blur to soften edges
            mask2 = cv2.GaussianBlur(mask2.astype(float), (5, 5), 0)
            
            result = img_bgr * mask2[:, :, np.newaxis]
            result = np.clip(result, 0, 255).astype(np.uint8)
            return result
        except:
            return img_bgr

def detect_face_multi_scale(img_bgr):
    """Multi-scale face detection with quality filtering"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Try dlib HOG detector first
    dets = hog_detector(gray, 1)
    if len(dets) > 0:
        rect = dets[0]
        face_rect = (rect.left(), rect.top(), rect.width(), rect.height())
        confidence = 1.0
        return face_rect, confidence
    
    # Fallback to Haar Cascade with multiple scales
    faces = haar_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    
    if len(faces) == 0:
        raise ValueError("No face detected")
    
    # Select largest face
    face_rect = max(faces, key=lambda r: r[2] * r[3])
    confidence = 0.8
    
    return face_rect, confidence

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

def align_face(img_bgr, landmarks):
    """Align face based on eye positions"""
    if landmarks is None or len(landmarks) < 48:
        return img_bgr, 0.0
    
    # Eye centers
    left_eye = np.mean(landmarks[36:42], axis=0)
    right_eye = np.mean(landmarks[42:48], axis=0)
    
    # Compute rotation angle
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    angle = np.degrees(np.arctan2(dy, dx))
    
    # Rotate image
    h, w = img_bgr.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    aligned = cv2.warpAffine(img_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    
    return aligned, angle

def crop_lower_face_enhanced(img_bgr, landmarks, include_eyes=False):
    """Enhanced lower face cropping with landmarks, optionally including eyes"""
    if landmarks is None or len(landmarks) < 68:
        # Fallback: use bottom 60% of image or adjust for eyes
        h, w = img_bgr.shape[:2]
        if include_eyes:
            top = int(h * 0.2)  # Include more from top for eyes
        else:
            top = int(h * 0.4)
        roi = img_bgr[top:, :]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return cv2.resize(roi_gray, ROI_SIZE, interpolation=cv2.INTER_AREA)
    
    # Landmark-based cropping
    nose_tip = landmarks[29]
    chin = landmarks[8]
    jaw_left = landmarks[3]
    jaw_right = landmarks[13]
    mouth_left = landmarks[48]
    mouth_right = landmarks[54]
    
    if include_eyes:
        # Include eyes: set top to above eyebrows
        eyebrow_left = landmarks[17]  # Left eyebrow start
        eyebrow_right = landmarks[26]  # Right eyebrow end
        top = int(min(eyebrow_left[1], eyebrow_right[1]) - (chin[1] - nose_tip[1]) * 0.3)  # Margin above eyebrows
        top = max(0, top)  # Ensure not negative
    else:
        # Original: nose tip to chin
        top = int(nose_tip[1])
    
    # Weighted horizontal bounds
    left_x = jaw_left[0] * 0.6 + mouth_left[0] * 0.4
    right_x = jaw_right[0] * 0.6 + mouth_right[0] * 0.4
    
    left = int(left_x)
    right = int(right_x)
    bottom = int(chin[1])
    
    # Safety checks
    if left >= right or top >= bottom:
        h, w = img_bgr.shape[:2]
        if include_eyes:
            top = int(h * 0.2)
        else:
            top = int(h * 0.4)
        roi = img_bgr[top:, :]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return cv2.resize(roi_gray, ROI_SIZE, interpolation=cv2.INTER_AREA)
    
    # Expand with margins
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
        if include_eyes:
            top = int(h * 0.2)
        else:
            top = int(h * 0.4)
        roi = img_bgr[top:, :]
    
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.resize(roi_gray, ROI_SIZE, interpolation=cv2.INTER_AREA)

# ---------------------------
# Preview/Test functions (for development and debugging)
# ---------------------------

def preview_augmentations(image_path, include_eyes=None, num_pose=3, num_lighting=3):
    """
    Preview augmentation pipeline for a single image
    
    Args:
        image_path: Path to image file
        include_eyes: Whether to include eyes in cropping
        num_pose: Number of pose augmentations to generate
        num_lighting: Number of lighting augmentations to generate
    """
    print(f"Previewing augmentations for: {image_path}")
    print(f"Include eyes: {include_eyes}")
    print(f"Pose augmentations: {num_pose}, Lighting augmentations: {num_lighting}")
    print()
    
    # Show full augmentation preview (3 rows: preprocessing, pose, lighting)
    print("Showing augmentation preview...")
    all_rois = robust_preprocess_face(
        image_path, 
        show=True, 
        augment=True,  # Show full augmentation grid
        include_eyes=include_eyes
    )
    
    print(f"Generated {len(all_rois)} total ROIs:")
    print("  - 1 original")
    print(f"  - {len(all_rois)-1} augmented versions")
    
    # Show individual augmentations if wanted
    show_individual = input("\nShow individual augmentations? (y/n): ").lower().strip()
    if show_individual == 'y':
        # Show all ROIs in a grid
        n_rois = len(all_rois)
        cols = 4
        rows = (n_rois + cols - 1) // cols
        
        fig, axs = plt.subplots(rows, cols, figsize=(16, 4*rows))
        axs = axs.flatten() if rows > 1 else [axs] if cols == 1 else axs
        
        for i, roi in enumerate(all_rois):
            axs[i].imshow(roi, cmap='gray')
            if i == 0:
                axs[i].set_title("Original")
            elif i <= 3:
                axs[i].set_title(f"Pose {i}")
            elif i <= 5:
                axs[i].set_title(f"Lighting {i-3}")
            else:
                axs[i].set_title(f"Noise {i-5}")
            axs[i].axis("off")
        
        # Hide unused subplots
        for i in range(len(all_rois), len(axs)):
            axs[i].axis("off")
            
        plt.tight_layout()
        plt.show()

# Example usage:
# preview_augmentations("path/to/image.jpg", include_eyes=True)
# ---------------------------

def generate_3d_pose_augmentations(roi_gray, num_augments=5):
    """Generate 3D-like pose variations using perspective transforms
    
    Creates pose variations including:
    - Moderate left/right turns (10-20% offset)
    - Up/down tilts (10% offset)
    - Diagonal perspective distortions
    - Angle rotations
    """
    h, w = roi_gray.shape
    augmented = []
    
    # Original
    augmented.append(roi_gray)
    
    # Perspective transform matrices for moderate pose variations
    transforms = [
        # Moderate left turn
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
        np.float32([[w*0.1, 0], [w, 0], [w*0.9, h], [0, h]]),
        
        # Moderate right turn
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
        np.float32([[0, 0], [w*0.9, 0], [w, h], [w*0.1, h]]),
        
        # Upward tilt
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
        np.float32([[0, h*0.1], [w, h*0.1], [w, h], [0, h]]),
        
        # Downward tilt
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
        np.float32([[0, 0], [w, 0], [w, h*0.9], [0, h*0.9]]),
        
        # Diagonal tilt (left-up)
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
        np.float32([[w*0.08, h*0.08], [w*0.92, h*0.08], [w*0.92, h*0.92], [w*0.08, h*0.92]]),
        
        # Diagonal tilt (right-down)
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
        np.float32([[0, h*0.05], [w, h*0.05], [w, h*0.95], [0, h*0.95]]),
        
        # Strong left turn
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
        np.float32([[w*0.2, 0], [w, 0], [w*0.8, h], [0, h]]),
        
        # Strong right turn
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
        np.float32([[0, 0], [w*0.8, 0], [w, h], [w*0.2, h]]),
    ]
    
    for i in range(0, min(len(transforms), num_augments * 2), 2):
        if i + 1 >= len(transforms):
            break
        src_pts = transforms[i]
        dst_pts = transforms[i + 1]
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(roi_gray, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        augmented.append(warped)
        
        if len(augmented) >= num_augments + 1:
            break
    
    return augmented

def generate_lighting_augmentations(roi_gray, num_augments=3):
    """Generate lighting variations"""
    augmented = []
    
    # Original
    augmented.append(roi_gray)
    
    # Brightness variations - first is darker, second is brighter
    for factor in [0.3, 1.3]:  # 0.3 = very dark, 1.3 = brighter
        adjusted = np.clip(roi_gray.astype(float) * factor, 0, 255).astype(np.uint8)
        augmented.append(adjusted)
        if len(augmented) >= num_augments + 1:
            break
    
    # Gamma correction
    if len(augmented) < num_augments + 1:
        for gamma in [0.8, 1.2]:
            table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
            corrected = cv2.LUT(roi_gray, table)
            augmented.append(corrected)
            if len(augmented) >= num_augments + 1:
                break
    
    return augmented[:num_augments + 1]

def generate_geometric_augmentations(roi_gray, num_augments=3):
    """
    Generate geometric augmentations: rotation, scaling, and slight translations.
    These help the model be robust to slight pose variations.
    """
    h, w = roi_gray.shape
    center = (w // 2, h // 2)
    augmented = []
    
    # Rotation angles and scale factors
    augment_params = [
        {'angle': -8, 'scale': 1.0},   # Slight left tilt
        {'angle': 8, 'scale': 1.0},    # Slight right tilt
        {'angle': 0, 'scale': 1.05},   # Slight zoom in
        {'angle': 0, 'scale': 0.95},   # Slight zoom out
        {'angle': -5, 'scale': 1.03},  # Combined left + zoom
        {'angle': 5, 'scale': 0.97},   # Combined right + shrink
    ]
    
    for i, params in enumerate(augment_params[:num_augments]):
        M = cv2.getRotationMatrix2D(center, params['angle'], params['scale'])
        rotated = cv2.warpAffine(roi_gray, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        augmented.append(rotated)
    
    return augmented


def generate_noise_augmentations(roi_gray, num_augments=2):
    """
    Generate noise augmentations to improve robustness to image quality.
    """
    augmented = []
    
    # Gaussian noise
    if num_augments >= 1:
        noise = np.random.normal(0, 10, roi_gray.shape).astype(np.float32)
        noisy = np.clip(roi_gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        augmented.append(noisy)
    
    # Gaussian blur (simulates slight defocus)
    if num_augments >= 2:
        blurred = cv2.GaussianBlur(roi_gray, (3, 3), 0)
        augmented.append(blurred)
    
    # Salt and pepper noise (rare but useful)
    if num_augments >= 3:
        sp_noise = roi_gray.copy()
        prob = 0.01
        # Salt
        salt = np.random.random(roi_gray.shape) < prob
        sp_noise[salt] = 255
        # Pepper
        pepper = np.random.random(roi_gray.shape) < prob
        sp_noise[pepper] = 0
        augmented.append(sp_noise)
    
    return augmented

# ---------------------------
# Main preprocessing pipeline
# ---------------------------

def robust_preprocess_face(image_path, show=False, augment=False, include_eyes=None):
    """
    Complete preprocessing pipeline with optional augmentation and eye inclusion
    
    Args:
        show: If True, displays preprocessing steps and augmentations (if augment=True)
             - Without augmentation: Shows 2x3 grid of preprocessing steps
             - With augmentation: Shows 3x4 grid including pose and lighting augmentations
        augment: If True, generates additional augmented versions of the face ROI
        include_eyes: If True, include eyes in cropping. If None, use global config.
    
    Returns:
        - Without augmentation: single ROI
        - With augmentation: list of augmented ROIs
    
    To preview augmentations:
        robust_preprocess_face("image.jpg", show=True, augment=True)
    """
    if include_eyes is None:
        include_eyes = INCLUDE_EYES
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    # Detect face
    face_rect, confidence = detect_face_multi_scale(img)
    
    # Get landmarks early for precise background removal
    gray_temp = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    landmarks = get_facial_landmarks(gray_temp, face_rect)
    
    # Remove background using landmark-based masking
    img_no_bg = remove_background_grabcut(img, face_rect, landmarks)
    
    # Convert to grayscale and normalize lighting
    gray = cv2.cvtColor(img_no_bg, cv2.COLOR_BGR2GRAY)
    gray_normalized = advanced_lighting_normalize(gray)
    
    # Update landmarks on normalized image if needed
    if landmarks is None:
        landmarks = get_facial_landmarks(gray_normalized, face_rect)
    
    img_processed = cv2.cvtColor(gray_normalized, cv2.COLOR_GRAY2BGR)
    
    # Align face
    img_aligned, angle = align_face(img_processed, landmarks)
    
    # Update landmarks after rotation
    if landmarks is not None and angle != 0:
        h, w = img_processed.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        landmarks_homog = np.hstack([landmarks, np.ones((landmarks.shape[0], 1))])
        landmarks = (M @ landmarks_homog.T).T
    
    # Crop lower face
    roi = crop_lower_face_enhanced(img_aligned, landmarks, include_eyes=include_eyes)

    if show:
        if augment:
            # Show preprocessing + augmentations in a 3x4 grid
            fig, axs = plt.subplots(3, 4, figsize=(16, 12))
            
            # Row 1: Preprocessing steps
            axs[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axs[0, 0].set_title("Original")
            axs[0, 0].axis("off")
            
            axs[0, 1].imshow(cv2.cvtColor(img_no_bg, cv2.COLOR_BGR2RGB))
            axs[0, 1].set_title("Background Removed")
            axs[0, 1].axis("off")
            
            axs[0, 2].imshow(gray_normalized, cmap='gray')
            axs[0, 2].set_title("Lighting Normalized")
            axs[0, 2].axis("off")
            
            axs[0, 3].imshow(cv2.cvtColor(img_aligned, cv2.COLOR_BGR2RGB))
            axs[0, 3].set_title(f"Aligned ({angle:.1f}°)")
            axs[0, 3].axis("off")
            
            # Row 2: Original ROI + Pose augmentations
            axs[1, 0].imshow(roi, cmap='gray')
            axs[1, 0].set_title(f"Original ROI\n{'with eyes' if include_eyes else 'lower face'}")
            axs[1, 0].axis("off")
            
            # Generate and show pose augmentations
            pose_augs = generate_3d_pose_augmentations(roi, num_augments=3)
            for i in range(1, min(4, len(pose_augs))):
                axs[1, i].imshow(pose_augs[i], cmap='gray')
                axs[1, i].set_title(f"Pose Aug {i}")
                axs[1, i].axis("off")
            
            # Row 3: Lighting + Noise augmentations
            lighting_augs = generate_lighting_augmentations(roi, num_augments=2)
            for i in range(min(3, len(lighting_augs))):  # Original + 2 augs = 3 max
                axs[2, i].imshow(lighting_augs[i], cmap='gray')
                if i == 0:
                    axs[2, i].set_title("Original")
                else:
                    axs[2, i].set_title(f"Lighting Aug {i}")
                axs[2, i].axis("off")
            
            # Noise augmentation in last slot
            noise_augs = generate_noise_augmentations(roi, num_augments=1)
            if noise_augs:
                axs[2, 3].imshow(noise_augs[0], cmap='gray')
                axs[2, 3].set_title("Noise Aug")
                axs[2, 3].axis("off")
            else:
                axs[2, 3].axis("off")
            
            # Hide unused subplots
            for i in range(len(pose_augs), 4):
                axs[1, i].axis("off")
            for i in range(len(lighting_augs), 3):
                axs[2, i].axis("off")
                
        else:
            # Show only preprocessing steps (original behavior)
            fig, axs = plt.subplots(2, 3, figsize=(12, 8))
            axs[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axs[0, 0].set_title("Original")
            axs[0, 0].axis("off")
            
            axs[0, 1].imshow(cv2.cvtColor(img_no_bg, cv2.COLOR_BGR2RGB))
            axs[0, 1].set_title("Background Removed")
            axs[0, 1].axis("off")
            
            axs[0, 2].imshow(gray_normalized, cmap='gray')
            axs[0, 2].set_title("Lighting Normalized")
            axs[0, 2].axis("off")
            
            axs[1, 0].imshow(cv2.cvtColor(img_aligned, cv2.COLOR_BGR2RGB))
            axs[1, 0].set_title(f"Aligned ({angle:.1f}deg)")
            axs[1, 0].axis("off")
            
            axs[1, 1].imshow(roi, cmap='gray')
            axs[1, 1].set_title(f"Face ROI {ROI_SIZE}\n{'with eyes' if include_eyes else 'lower face'}")
            axs[1, 1].axis("off")
            
            axs[1, 2].axis("off")
        
        plt.tight_layout()
        plt.show()
    
    if not augment:
        return roi
    
    # Generate augmentations
    pose_augs = generate_3d_pose_augmentations(roi, num_augments=3)
    lighting_augs = generate_lighting_augmentations(roi, num_augments=2)  # Only 2 lighting augs
    noise_augs = generate_noise_augmentations(roi, num_augments=1)
    
    # Combine all augmentations (avoid duplicates)
    all_augs = [roi]  # Original first
    all_augs.extend(pose_augs[1:])  # Skip original in pose_augs
    all_augs.extend(lighting_augs[1:])  # Skip original in lighting_augs (2 augs)
    all_augs.extend(noise_augs)  # Noise augmentations
    
    return all_augs

# ---------------------------
# Feature extraction (DWT)
# ---------------------------

def extract_dwt_features(roi_gray, dwt_level=DWT_DECOMPOSITION_LEVEL, wavelet='haar', use_all_subbands=None):
    """
    Extract DWT features from grayscale ROI
    
    Args:
        roi_gray: Grayscale face ROI (128x128)
        dwt_level: Number of decomposition levels (default: 3)
        wavelet: Wavelet type (default: 'haar')
        use_all_subbands: If True, use LL+LH+HL+HH; if False, use only LL
                         If None, uses global USE_ALL_SUBBANDS config
    
    Returns:
        Flattened feature vector
        
    DWT Decomposition Structure (level=3, 128x128 input):
        Level 1: LL1(64x64), LH1(64x64), HL1(64x64), HH1(64x64)
        Level 2: LL2(32x32), LH2(32x32), HL2(32x32), HH2(32x32)
        Level 3: LL3(16x16), LH3(16x16), HL3(16x16), HH3(16x16)
        
    coeffs structure:
        coeffs[0] = LL3 (final approximation)
        coeffs[1] = (LH3, HL3, HH3) - level 3 details
        coeffs[2] = (LH2, HL2, HH2) - level 2 details
        coeffs[3] = (LH1, HL1, HH1) - level 1 details
    
    Feature sizes (128x128 input, 3 levels):
        - LL only: 16x16 = 256 features
        - All subbands (final level): 16x16 * 4 = 1024 features
        - All subbands (all levels): 256 + 3*(1024+4096+16384) = much larger
    """
    if use_all_subbands is None:
        use_all_subbands = USE_ALL_SUBBANDS
    
    arr = roi_gray.astype(np.float32) / 255.0
    coeffs = pywt.wavedec2(arr, wavelet=wavelet, level=dwt_level)
    
    # coeffs[0] is the final LL (approximation) subband
    LL = coeffs[0]
    
    if not use_all_subbands:
        # Original behavior: only LL subband
        return LL.flatten()
    
    # Use all 4 subbands from the final decomposition level
    # coeffs[1] contains (LH, HL, HH) for the deepest level
    LH, HL, HH = coeffs[1]
    
    # Concatenate all subbands: LL + LH + HL + HH
    features = np.concatenate([
        LL.flatten(),   # Approximation (low-low frequencies) - overall structure
        LH.flatten(),   # Horizontal details (low-high) - horizontal edges
        HL.flatten(),   # Vertical details (high-low) - vertical edges
        HH.flatten()    # Diagonal details (high-high) - diagonal edges/textures
    ])
    
    return features

def extract_dwt_features_multi_level(roi_gray, dwt_level=DWT_DECOMPOSITION_LEVEL, wavelet='haar'):
    """
    Extract DWT features from ALL decomposition levels (more features, potentially better)
    
    This extracts subbands from all levels, not just the final level.
    Results in more features but captures multi-scale information.
    
    Args:
        roi_gray: Grayscale face ROI
        dwt_level: Number of decomposition levels
        wavelet: Wavelet type
    
    Returns:
        Flattened feature vector containing all subbands from all levels
    """
    arr = roi_gray.astype(np.float32) / 255.0
    coeffs = pywt.wavedec2(arr, wavelet=wavelet, level=dwt_level)
    
    features = []
    
    # Add LL (approximation) from final level
    features.append(coeffs[0].flatten())
    
    # Add detail subbands (LH, HL, HH) from each level
    for level_coeffs in coeffs[1:]:
        LH, HL, HH = level_coeffs
        features.append(LH.flatten())
        features.append(HL.flatten())
        features.append(HH.flatten())
    
    return np.concatenate(features)

# ---------------------------
# Dataset loading with augmentation
# ---------------------------

def load_dataset(dataset_path, augment=False, include_eyes=None, verbose=True):
    """Load dataset with optional augmentation and eye inclusion"""
    if include_eyes is None:
        include_eyes = INCLUDE_EYES
    X = []
    y = []
    
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError("Dataset folder not found: " + dataset_path)
    
    for label in sorted(os.listdir(dataset_path)):
        p_label = os.path.join(dataset_path, label)
        if not os.path.isdir(p_label):
            continue
        for fname in sorted(os.listdir(p_label)):
            fpath = os.path.join(p_label, fname)
            try:
                rois = robust_preprocess_face(fpath, show=False, augment=augment, include_eyes=include_eyes)
                 
                # Handle both single ROI and list of ROIs
                if not isinstance(rois, list):
                    rois = [rois]
                
                for roi in rois:
                    feat = extract_dwt_features(roi)
                    X.append(feat)
                    y.append(label)
                
                if verbose:
                    aug_info = f" (+{len(rois)-1} aug)" if augment and len(rois) > 1 else ""
                    print(f"[OK] {label}/{fname}{aug_info}")
                    
            except Exception as e:
                if verbose:
                    print(f"[SKIP] {label}/{fname} -> {e}")
    
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=object)
    
    if augment:
        print(f"\n[INFO] Total samples with augmentation: {len(X)}")
    
    return X, y

# ---------------------------
# Save/Load helpers
# ---------------------------

def save_pipeline_joblib(pipeline, metadata, path=PICKLE_FN):
    """Save pipeline to pickle file"""
    payload = {"pipeline": pipeline, "metadata": metadata}
    joblib.dump(payload, path, compress=3)
    print("[SAVE] Pipeline saved to", path)


def save_pipeline_h5(pipeline, metadata, path):
    """Save pipeline components to HDF5 file for better portability"""
    import json
    
    scaler = pipeline.named_steps["scaler"]
    pca = pipeline.named_steps["pca"]
    svc = pipeline.named_steps["svc"]
    
    with h5py.File(path, 'w') as f:
        # Save metadata as JSON string
        f.attrs['metadata'] = json.dumps(metadata)
        
        # Save StandardScaler parameters
        scaler_grp = f.create_group('scaler')
        scaler_grp.create_dataset('mean_', data=scaler.mean_)
        scaler_grp.create_dataset('var_', data=scaler.var_)
        scaler_grp.create_dataset('scale_', data=scaler.scale_)
        scaler_grp.attrs['n_features_in_'] = scaler.n_features_in_
        scaler_grp.attrs['n_samples_seen_'] = scaler.n_samples_seen_
        
        # Save PCA parameters
        pca_grp = f.create_group('pca')
        pca_grp.create_dataset('components_', data=pca.components_)
        pca_grp.create_dataset('mean_', data=pca.mean_)
        pca_grp.create_dataset('explained_variance_', data=pca.explained_variance_)
        pca_grp.create_dataset('explained_variance_ratio_', data=pca.explained_variance_ratio_)
        pca_grp.create_dataset('singular_values_', data=pca.singular_values_)
        pca_grp.attrs['n_components_'] = pca.n_components_
        pca_grp.attrs['n_features_in_'] = pca.n_features_in_
        pca_grp.attrs['n_samples_'] = pca.n_samples_
        if hasattr(pca, 'noise_variance_'):
            pca_grp.attrs['noise_variance_'] = pca.noise_variance_
        
        # Save SVC parameters
        svc_grp = f.create_group('svc')
        svc_grp.create_dataset('support_vectors_', data=svc.support_vectors_)
        svc_grp.create_dataset('dual_coef_', data=svc.dual_coef_)
        svc_grp.create_dataset('intercept_', data=svc.intercept_)
        svc_grp.create_dataset('support_', data=svc.support_)
        svc_grp.create_dataset('n_support_', data=svc.n_support_)
        
        # Save classes as strings
        classes_encoded = [c.encode('utf-8') if isinstance(c, str) else str(c).encode('utf-8') for c in svc.classes_]
        svc_grp.create_dataset('classes_', data=classes_encoded)
        
        # SVC attributes
        svc_grp.attrs['kernel'] = svc.kernel
        svc_grp.attrs['C'] = svc.C
        svc_grp.attrs['gamma'] = str(svc.gamma) if isinstance(svc.gamma, str) else svc.gamma
        svc_grp.attrs['degree'] = svc.degree
        svc_grp.attrs['coef0'] = svc.coef0
        svc_grp.attrs['probability'] = svc.probability
        
        # Save probability parameters if available (use internal names)
        if hasattr(svc, '_probA') and svc._probA is not None:
            svc_grp.create_dataset('probA_', data=svc._probA)
        elif hasattr(svc, 'probA_') and svc.probA_ is not None:
            svc_grp.create_dataset('probA_', data=svc.probA_)
        if hasattr(svc, '_probB') and svc._probB is not None:
            svc_grp.create_dataset('probB_', data=svc._probB)
        elif hasattr(svc, 'probB_') and svc.probB_ is not None:
            svc_grp.create_dataset('probB_', data=svc.probB_)
        
        # Save _gamma for actual computed gamma value
        if hasattr(svc, '_gamma'):
            svc_grp.attrs['_gamma'] = svc._gamma
    
    print("[SAVE] Pipeline saved to", path)


def load_pipeline_h5(path):
    """Load pipeline from HDF5 file"""
    import json
    
    with h5py.File(path, 'r') as f:
        # Load metadata
        metadata = json.loads(f.attrs['metadata'])
        
        # Reconstruct StandardScaler
        scaler = StandardScaler()
        scaler_grp = f['scaler']
        scaler.mean_ = scaler_grp['mean_'][:]
        scaler.var_ = scaler_grp['var_'][:]
        scaler.scale_ = scaler_grp['scale_'][:]
        scaler.n_features_in_ = scaler_grp.attrs['n_features_in_']
        scaler.n_samples_seen_ = scaler_grp.attrs['n_samples_seen_']
        
        # Reconstruct PCA
        pca_grp = f['pca']
        n_components = pca_grp.attrs['n_components_']
        pca = PCA(n_components=n_components)
        pca.components_ = pca_grp['components_'][:]
        pca.mean_ = pca_grp['mean_'][:]
        pca.explained_variance_ = pca_grp['explained_variance_'][:]
        pca.explained_variance_ratio_ = pca_grp['explained_variance_ratio_'][:]
        pca.singular_values_ = pca_grp['singular_values_'][:]
        pca.n_components_ = n_components
        pca.n_features_in_ = pca_grp.attrs['n_features_in_']
        pca.n_samples_ = pca_grp.attrs['n_samples_']
        if 'noise_variance_' in pca_grp.attrs:
            pca.noise_variance_ = pca_grp.attrs['noise_variance_']
        
        # Reconstruct SVC
        svc_grp = f['svc']
        gamma_val = svc_grp.attrs['gamma']
        if isinstance(gamma_val, bytes):
            gamma_val = gamma_val.decode('utf-8')
        try:
            gamma_val = float(gamma_val)
        except ValueError:
            pass  # Keep as string like 'scale'
        
        svc = SVC(
            kernel=svc_grp.attrs['kernel'],
            C=svc_grp.attrs['C'],
            gamma=gamma_val,
            degree=svc_grp.attrs['degree'],
            coef0=svc_grp.attrs['coef0'],
            probability=bool(svc_grp.attrs['probability']),
            class_weight='balanced'
        )
        
        # Load data needed for reconstruction
        support_vectors = svc_grp['support_vectors_'][:]
        dual_coef = svc_grp['dual_coef_'][:]
        intercept = svc_grp['intercept_'][:]
        support = svc_grp['support_'][:]
        n_support = svc_grp['n_support_'][:]
        
        # Decode classes
        classes_raw = svc_grp['classes_'][:]
        classes = np.array([c.decode('utf-8') if isinstance(c, bytes) else c for c in classes_raw])
        
        # Set fitted attributes directly via __dict__ to bypass property restrictions
        svc.__dict__['support_vectors_'] = support_vectors
        svc.__dict__['_dual_coef_'] = dual_coef
        svc.__dict__['_intercept_'] = intercept
        svc.__dict__['support_'] = support
        svc.__dict__['_n_support'] = n_support
        svc.__dict__['classes_'] = classes
        svc.__dict__['n_features_in_'] = support_vectors.shape[1]
        svc.__dict__['_sparse'] = False
        svc.__dict__['fit_status_'] = 0
        svc.__dict__['shape_fit_'] = (support_vectors.shape[0], support_vectors.shape[1])
        
        # Load probability parameters
        if 'probA_' in svc_grp:
            svc.__dict__['_probA'] = svc_grp['probA_'][:]
        if 'probB_' in svc_grp:
            svc.__dict__['_probB'] = svc_grp['probB_'][:]
        
        if '_gamma' in svc_grp.attrs:
            svc.__dict__['_gamma'] = svc_grp.attrs['_gamma']
        
        # Create pipeline
        pipeline = Pipeline([
            ("scaler", scaler),
            ("pca", pca),
            ("svc", svc)
        ])
    
    return pipeline, metadata


def load_pipeline(path=PICKLE_FN):
    """Load pipeline from pickle or H5 file"""
    if path.endswith('.h5'):
        return load_pipeline_h5(path)
    data = joblib.load(path)
    return data["pipeline"], data.get("metadata", {})

# ---------------------------
# Training pipeline
# ---------------------------

def train_pipeline(dataset_path, augment=False, include_eyes=None, use_grid_search=False, use_optuna=False, optuna_trials=30):
    """Train a robust face recognition pipeline with PCA + calibrated SVM
    
    Args:
        dataset_path: Path to dataset folder (subfolders per class)
        augment: Enable 3D pose augmentation
        include_eyes: Include eyes in face ROI
        use_grid_search: Use GridSearchCV for hyperparameter tuning
        use_optuna: Use Optuna for hyperparameter tuning
        optuna_trials: Number of Optuna trials when use_optuna=True
    """

    if include_eyes is None:
        include_eyes = INCLUDE_EYES
    if use_optuna and use_grid_search:
        print("[WARN] Both Optuna and GridSearch requested; Optuna will be used and GridSearch skipped.")
        use_grid_search = False

    print("=" * 70)
    print(" " * 15 + "ROBUST FACE RECOGNITION TRAINING")
    print("=" * 70)
    print(f"Augmentation : {'ENABLED' if augment else 'DISABLED'}")
    print(f"Include Eyes : {'ENABLED' if include_eyes else 'DISABLED'}")
    print(f"Grid Search  : {'ENABLED' if use_grid_search else 'DISABLED (using defaults)'}")
    print(f"Optuna       : {'ENABLED' if use_optuna else 'DISABLED'}")
    print()

    # ------------------------------------------------------------
    # LOAD DATASET
    # ------------------------------------------------------------
    print("Loading dataset and extracting features...")
    X, y = load_dataset(dataset_path, augment=augment, include_eyes=include_eyes)

    if X.shape[0] == 0:
        raise RuntimeError("No samples loaded. Check dataset folder.")

    n_samples = X.shape[0]
    n_classes = len(np.unique(y))
    n_features = X.shape[1]
    
    print(f"\nDataset loaded: {n_samples} samples, {n_classes} classes, {n_features} features")

    # Holdout split for final evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    
    n_train = X_train.shape[0]
    print(f"Training set: {n_train} samples, Test set: {X_test.shape[0]} samples")

    # ------------------------------------------------------------
    # DEFAULT PARAMETERS (used when GridSearch is disabled)
    # ------------------------------------------------------------
    default_params = {
        "pca__n_components": 0.95,
        "pca__whiten": False,
        "svc__kernel": "rbf",
        "svc__C": 10,
        "svc__gamma": "scale",
    }
    best_model = None
    best_params = None
    grid_search_used = False
    optuna_used = False
    optuna_best_score = None

    # ------------------------------------------------------------
    # OPTUNA HYPERPARAMETER SEARCH (PCA + SVM)
    # ------------------------------------------------------------
    if use_optuna:
        try:
            import optuna
        except ImportError as exc:
            raise ImportError("Optuna is not installed. Please install it with 'pip install optuna'.") from exc

        cv = StratifiedKFold(n_splits=min(5, n_classes), shuffle=True, random_state=42)

        def objective(trial):
            n_components = trial.suggest_float("pca__n_components", 0.80, 0.99)
            whiten = trial.suggest_categorical("pca__whiten", [True, False])
            C_val = trial.suggest_float("svc__C", 1e-1, 1e3, log=True)
            gamma_val = trial.suggest_float("svc__gamma", 1e-4, 1.0, log=True)

            pipe_obj = Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(
                    n_components=n_components,
                    whiten=whiten,
                    svd_solver="full",
                    random_state=42
                )),
                ("svc", SVC(
                    C=C_val,
                    kernel="rbf",
                    gamma=gamma_val,
                    probability=True,
                    class_weight="balanced",
                    random_state=42
                )),
            ])

            scores = cross_val_score(
                pipe_obj,
                X_train,
                y_train,
                cv=cv,
                scoring="accuracy",
                n_jobs=1  # Set to 1 for Optuna parallelization
            )
            return scores.mean()

        print(f"\nRunning Optuna study for PCA+SVM ({optuna_trials} trials)...")
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=optuna_trials, n_jobs=-1, show_progress_bar=True)

        optuna_used = True
        optuna_best_score = study.best_value
        best_params = {
            "pca__n_components": study.best_params["pca__n_components"],
            "pca__whiten": study.best_params["pca__whiten"],
            "svc__kernel": "rbf",
            "svc__C": study.best_params["svc__C"],
            "svc__gamma": study.best_params["svc__gamma"],
        }

        print("\nOptuna best params:")
        for k, v in best_params.items():
            print(f"  {k}: {v}")
        print(f"  CV accuracy: {optuna_best_score:.4f}")

        best_model = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(
                n_components=best_params["pca__n_components"],
                whiten=best_params["pca__whiten"],
                svd_solver="full",
                random_state=42
            )),
            ("svc", SVC(
                C=best_params["svc__C"],
                kernel=best_params["svc__kernel"],
                gamma=best_params["svc__gamma"],
                probability=True,
                class_weight="balanced",
                random_state=42
            )),
        ])
        best_model.fit(X_train, y_train)

    # ------------------------------------------------------------
    # GRID SEARCH (only if Optuna not used)
    # ------------------------------------------------------------
    if best_model is None and use_grid_search:
        param_grid = {
            "pca__n_components": [0.95],
            "pca__whiten": [False],
            "svc__kernel": ["rbf"],
            "svc__C": [0.1, 1, 10],
            "svc__gamma": ["scale"],
        }

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(svd_solver="full", random_state=42)),
            ("svc", SVC(probability=True, class_weight="balanced", random_state=42)),
        ])

        cv = StratifiedKFold(n_splits=min(5, n_classes), shuffle=True, random_state=42)

        grid = GridSearchCV(
            pipe,
            param_grid,
            cv=cv,
            scoring="accuracy",
            verbose=2,
            n_jobs=-1,
            error_score='raise'
        )

        print("\nRunning Grid Search (this may take a while)...")
        try:
            grid.fit(X_train, y_train)
        except Exception as e:
            print(f"\nGrid Search failed: {e}")
            print("\nFalling back to simple training with default parameters...")
        else:
            grid_search_used = True
            print("\nBest parameters found:")
            print(grid.best_params_)
            best_model = grid.best_estimator_
            best_params = grid.best_params_

    # ------------------------------------------------------------
    # SIMPLE TRAINING (fallback or when tuning disabled)
    # ------------------------------------------------------------
    if best_model is None:
        print("\nTraining with default parameters...")
        print(f"  PCA n_components: {default_params['pca__n_components']}")
        print(f"  PCA whiten: {default_params['pca__whiten']}")
        print(f"  SVC kernel: {default_params['svc__kernel']}")
        print(f"  SVC C: {default_params['svc__C']}")
        print(f"  SVC gamma: {default_params['svc__gamma']}")
        
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(
                n_components=default_params["pca__n_components"],
                whiten=default_params["pca__whiten"],
                svd_solver="full",
                random_state=42
            )),
            ("svc", SVC(
                C=default_params["svc__C"],
                kernel=default_params["svc__kernel"],
                gamma=default_params["svc__gamma"],
                probability=True,
                class_weight="balanced",
                random_state=42
            )),
        ])
        pipe.fit(X_train, y_train)
        best_model = pipe
        best_params = default_params
        print("Training complete!")

    # ------------------------------------------------------------
    # FINAL EVALUATION & SAVE MODELS WITH DIFFERENT C VALUES
    # ------------------------------------------------------------
    print("\nTraining and evaluating models with different C values...")
    
    c_values = [0.3, 0.5, 0.7, 0.9]
    best_test_acc = 0
    best_c_model = None
    best_c_value = None
    
    for c_val in c_values:
        print(f"\n{'='*50}")
        print(f"Training model with C = {c_val}")
        print(f"{'='*50}")
        
        # Get other parameters from best_params or defaults
        if best_params is not None:
            n_comp = best_params.get("pca__n_components", 0.95)
            whiten = best_params.get("pca__whiten", False)
            gamma_val = best_params.get("svc__gamma", "scale")
        else:
            n_comp = 0.95
            whiten = False
            gamma_val = "scale"
        
        # Create pipeline with specific C value
        pipe_c = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(
                n_components=n_comp,
                whiten=whiten,
                svd_solver="full",
                random_state=42
            )),
            ("svc", SVC(
                C=c_val,
                kernel="rbf",
                gamma=gamma_val,
                probability=True,
                class_weight="balanced",
                random_state=42
            )),
        ])
        
        # Train
        pipe_c.fit(X_train, y_train)
        
        # Evaluate
        y_pred = pipe_c.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)
        print(f"Test Accuracy (C={c_val}): {test_acc:.4f} ({test_acc*100:.2f}%)")
        
        # Track best model
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_c_model = pipe_c
            best_c_value = c_val
        
        # Save model with C value in filename (both pkl and h5)
        model_filename_pkl = os.path.join(MODEL_DIR, f"pipeline_C{c_val}.pkl")
        model_filename_h5 = os.path.join(MODEL_DIR, f"pipeline_C{c_val}.h5")
        
        c_params = {
            "pca__n_components": n_comp,
            "pca__whiten": whiten,
            "svc__kernel": "rbf",
            "svc__C": c_val,
            "svc__gamma": gamma_val if not isinstance(gamma_val, str) else gamma_val,
        }
        
        metadata = {
            "created_at": datetime.utcnow().isoformat() + "Z",
            "dwt_level": DWT_DECOMPOSITION_LEVEL,
            "roi_size": ROI_SIZE,
            "augmentation": augment,
            "include_eyes": include_eyes,
            "best_params": c_params,
            "test_accuracy": float(test_acc),
            "n_samples": int(X.shape[0]),
            "n_classes": int(n_classes),
            "grid_search_used": grid_search_used,
            "optuna_used": optuna_used,
            "optuna_best_cv": float(optuna_best_score) if optuna_best_score is not None else None,
            "optuna_trials": int(optuna_trials) if optuna_used else 0,
            "c_value": c_val,
        }
        
        # Save both formats
        save_pipeline_joblib(pipe_c, metadata, path=model_filename_pkl)
        save_pipeline_h5(pipe_c, metadata, path=model_filename_h5)
    
    # Summary
    print(f"\n{'='*70}")
    print("MODEL TRAINING SUMMARY")
    print(f"{'='*70}")
    print(f"Models saved:")
    for c_val in c_values:
        print(f"  - models/pipeline_C{c_val}.pkl")
        print(f"  - models/pipeline_C{c_val}.h5")
    print(f"\nBest performing model: C={best_c_value} with accuracy {best_test_acc:.4f} ({best_test_acc*100:.2f}%)")
    
    # Use best model for learning curve
    best_model = best_c_model
    test_acc = best_test_acc

    # ------------------------------------------------------------
    # LEARNING CURVE
    # ------------------------------------------------------------
    print("\nGenerating learning curve...")
    train_sizes, train_scores, val_scores = learning_curve(
        best_model, X_train, y_train,
        cv=3, scoring="accuracy",
        train_sizes=np.linspace(0.3, 1.0, 5),
        n_jobs=-1
    )

    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_scores.mean(axis=1), 'o-', label="Training")
    plt.plot(train_sizes, val_scores.mean(axis=1), 'o-', label="Validation")
    plt.title("Learning Curve - Robust Model")
    plt.xlabel("Training Examples")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.legend()
    plt.show()

    # ------------------------------------------------------------
    # PCA VARIANCE PLOT
    # ------------------------------------------------------------
    pca = best_model.named_steps["pca"]
    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Scree plot
    ax1.bar(range(1, len(evr) + 1), evr)
    ax1.set_title("Explained Variance Ratio (Individual)")
    ax1.set_xlabel("PC")
    ax1.set_ylabel("Variance")

    # Cumulative plot
    ax2.plot(cum_evr, marker='o')
    ax2.axhline(0.95, color='r', linestyle='--')
    ax2.set_title("Cumulative Explained Variance")
    ax2.set_xlabel("Number of Components")
    ax2.set_ylabel("Cumulative Variance")

    plt.show()

    print("\nTraining complete!")
    return best_model

# ---------------------------
# Testing utilities
# ---------------------------

def embedding_and_predict(pipeline, image_path, show=False, include_eyes=None):
    """Extract embedding and predict for a single image"""
    if include_eyes is None:
        include_eyes = INCLUDE_EYES
        
    roi = robust_preprocess_face(image_path, show=show, augment=False, include_eyes=include_eyes)
    feat = extract_dwt_features(roi)
    
    scaler = pipeline.named_steps["scaler"]
    pca = pipeline.named_steps["pca"]
    svc = pipeline.named_steps["svc"]
    
    feat_scaled = scaler.transform([feat])
    feat_pca = pca.transform(feat_scaled)
    pred = svc.predict(feat_pca)[0]
    prob = svc.predict_proba(feat_pca).max()
    
    return {
        "roi": roi,
        "feature_raw": feat,
        "feature_pca": feat_pca.flatten(),
        "prediction": pred,
        "prob": float(prob)
    }

def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors"""
    na = norm(a)
    nb = norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def test_images(pipeline_path, image_paths, include_eyes=None):
    """Test pipeline on provided images"""
    if include_eyes is None:
        include_eyes = INCLUDE_EYES
        
    pipeline, metadata = load_pipeline(pipeline_path)
    
    print("\n" + "=" * 70)
    print(" " * 20 + "TESTING RESULTS")
    print("=" * 70)
    print(f"Model trained: {metadata.get('created_at', 'Unknown')}")
    print(f"Training accuracy: {metadata.get('holdout_acc', 0)*100:.2f}%")
    print(f"Augmentation used: {metadata.get('augmentation', False)}")
    print(f"Include Eyes: {metadata.get('include_eyes', False)}")
    print("=" * 70)
    print()
    
    results = []
    for p in image_paths:
        try:
            res = embedding_and_predict(pipeline, p, show=False, include_eyes=include_eyes)
            results.append((p, res))
            print(f"✓ [{os.path.basename(p)}] → {res['prediction']} (confidence: {res['prob']:.2%})")
        except Exception as e:
            print(f"✗ [{os.path.basename(p)}] → Error: {e}")
            results.append((p, None))
    
    # Compute similarities if multiple images
    if len(results) >= 2:
        print("\n" + "-" * 70)
        print("Pairwise Similarities:")
        print("-" * 70)
        
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                if results[i][1] is not None and results[j][1] is not None:
                    a_pca = results[i][1]["feature_pca"]
                    b_pca = results[j][1]["feature_pca"]
                    cos_pca = cosine_similarity(a_pca, b_pca)
                    
                    name_i = os.path.basename(results[i][0])
                    name_j = os.path.basename(results[j][0])
                    
                    print(f"{name_i} ↔ {name_j}: {cos_pca:.4f} ({'Match' if cos_pca > 0.8 else 'Different'})")
    
    # Visualize results
    n = len(results)
    if n > 0:
        cols = min(4, n)
        rows = (n + cols - 1) // cols
        
        fig, axs = plt.subplots(rows, cols, figsize=(4*cols, 3*rows))
        if n == 1:
            axs = [axs]
        else:
            axs = axs.flatten() if n > cols else axs
        
        for idx, (p, r) in enumerate(results):
            ax = axs[idx] if isinstance(axs, (list, np.ndarray)) else axs
            
            if r is None:
                ax.text(0.5, 0.5, "FAILED", ha='center', va='center')
                ax.set_title(os.path.basename(p))
                ax.axis("off")
                continue
            
            ax.imshow(r["roi"], cmap="gray")
            ax.set_title(f"{os.path.basename(p)}\n{r['prediction']} ({r['prob']:.1%})")
            ax.axis("off")
        
        # Hide unused subplots
        for idx in range(n, len(axs) if isinstance(axs, (list, np.ndarray)) else 1):
            if isinstance(axs, (list, np.ndarray)):
                axs[idx].axis("off")
        
        plt.tight_layout()
        plt.show()
    
def test_batch_directory(pipeline_path, batch_dir, save_csv=None, include_eyes=None):
    """Test pipeline on all images in a directory"""
    if include_eyes is None:
        include_eyes = INCLUDE_EYES
        
    pipeline, metadata = load_pipeline(pipeline_path)
    
    print("\n" + "=" * 70)
    print(" " * 20 + "BATCH TESTING RESULTS")
    print("=" * 70)
    print(f"Model trained: {metadata.get('created_at', 'Unknown')}")
    print(f"Testing accuracy: {metadata.get('test_accuracy', 0)*100:.2f}%")
    print(f"C value: {metadata.get('c_value', 0)*100:.2f}%")
    print(f"Augmentation used: {metadata.get('augmentation', False)}")
    print(f"Include Eyes: {metadata.get('include_eyes', False)}")
    print(f"Testing directory: {batch_dir}")
    print("=" * 70)
    print()
    
    if not os.path.isdir(batch_dir):
        raise FileNotFoundError(f"Batch directory not found: {batch_dir}")
    
    # Collect all image files
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
    image_paths = []
    
    for root, dirs, files in os.walk(batch_dir):
        for file in files:
            if file.lower().endswith(image_extensions):
                image_paths.append(os.path.join(root, file))
    
    if not image_paths:
        print("No image files found in the directory!")
        return
    
    print(f"Found {len(image_paths)} images to process...")
    
    results = []
    successful_predictions = 0
    
    for i, img_path in enumerate(image_paths, 1):
        try:
            res = embedding_and_predict(pipeline, img_path, show=False, include_eyes=include_eyes)
            results.append((img_path, res))
            successful_predictions += 1
            print(f"[{i:3d}/{len(image_paths)}] ✓ {os.path.basename(img_path)} → {res['prediction']} ({res['prob']:.2%})")
        except Exception as e:
            print(f"[{i:3d}/{len(image_paths)}] ✗ {os.path.basename(img_path)} → Error: {e}")
            results.append((img_path, None))
    
    # Summary statistics
    print(f"\n{'='*70}")
    print("BATCH TESTING SUMMARY")
    print(f"{'='*70}")
    print(f"Total images: {len(image_paths)}")
    print(f"Successful predictions: {successful_predictions}")
    print(f"Failed predictions: {len(image_paths) - successful_predictions}")
    print(f"Success rate: {successful_predictions/len(image_paths)*100:.1f}%")
    
    # Group by predicted class
    if successful_predictions > 0:
        predictions = {}
        for img_path, res in results:
            if res is not None:
                pred = res['prediction']
                if pred not in predictions:
                    predictions[pred] = []
                predictions[pred].append((img_path, res['prob']))
        
        print(f"\nPredictions by class:")
        for pred_class, pred_list in sorted(predictions.items()):
            avg_conf = sum(prob for _, prob in pred_list) / len(pred_list)
            print(f"  {pred_class}: {len(pred_list)} images (avg confidence: {avg_conf:.2%})")
    
    # Save to CSV if requested
    if save_csv:
        import pandas as pd
        csv_data = []
        for img_path, res in results:
            if res is not None:
                csv_data.append({
                    'image_path': img_path,
                    'predicted_class': res['prediction'],
                    'confidence': res['prob']
                })
            else:
                csv_data.append({
                    'image_path': img_path,
                    'predicted_class': 'ERROR',
                    'confidence': 0.0
                })
        
        df = pd.DataFrame(csv_data)
        df.to_csv(save_csv, index=False)
        print(f"\nResults saved to: {save_csv}")
    
    print(f"{'='*70}")
# CLI
# ---------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Enhanced Face Recognition with 3D-like Augmentation"
    )
    parser.add_argument(
        "--mode",
        choices=["train", "test", "preview"],
        required=True,
        help="train, test, or preview mode"
    )
    parser.add_argument(
        "--dataset",
        default="dataset",
        help="dataset folder for training (subfolders per label)"
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="enable 3D pose and lighting augmentation during training"
    )
    parser.add_argument(
        "--include-eyes",
        action="store_true",
        help="include eyes in face cropping (default: crop lower face only)"
    )
    parser.add_argument(
        "--images",
        nargs="+",
        help="image paths for testing (individual images)"
    )
    parser.add_argument(
        "--batch",
        help="directory path for batch testing (all images in directory)"
    )
    parser.add_argument(
        "--csv",
        help="save batch results to CSV file"
    )
    parser.add_argument(
        "--grid-search",
        action="store_true",
        help="enable GridSearchCV for hyperparameter tuning (default: disabled, uses fixed params)"
    )
    parser.add_argument(
        "--optuna",
        action="store_true",
        help="enable Optuna hyperparameter tuning for PCA+SVM (overrides grid search if both set)"
    )
    parser.add_argument(
        "--optuna-trials",
        type=int,
        default=30,
        help="number of Optuna trials to run when --optuna is enabled (default: 30)"
    )
    parser.add_argument(
        "--preview",
        help="preview augmentations for a single image (shows preprocessing + augmentations)"
    )
    parser.add_argument(
        "--model",
        default=PICKLE_FN,
        help="path to saved pipeline pickle for testing (default: models/pipeline.pkl)"
    )
    parser.add_argument(
        "--c-value",
        type=float,
        choices=[0.1, 1.0, 10.0],
        help="C value for SVM (used to select model file: pipeline_C{c_value}.pkl)"
    )
    parser.add_argument(
        "--h5",
        action="store_true",
        help="Use H5 format model instead of pickle (for testing)"
    )
    
    args = parser.parse_args()
    
    if args.mode == "preview":
        if not args.preview:
            parser.error("--preview requires an image path")
        if not os.path.exists(args.preview):
            raise FileNotFoundError(f"Preview image not found: {args.preview}")
        preview_augmentations(args.preview, include_eyes=args.include_eyes)
        return
    
    if args.mode == "train":
        train_pipeline(
            args.dataset,
            augment=args.augment,
            include_eyes=args.include_eyes,
            use_grid_search=args.grid_search,
            use_optuna=args.optuna,
            optuna_trials=args.optuna_trials,
        )
    else:
        # Determine model path
        ext = ".h5" if args.h5 else ".pkl"
        if args.c_value is not None:
            model_path = os.path.join(MODEL_DIR, f"pipeline_C{args.c_value}{ext}")
        else:
            # Default to C=10 model if no c-value specified
            default_model = os.path.join(MODEL_DIR, f"pipeline_C0.9{ext}")
            fallback_model = os.path.join(MODEL_DIR, "optune_test_robust_pipeline.pkl")
            model_path = default_model if os.path.exists(default_model) else fallback_model
            
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        if args.batch:
            # Batch testing mode
            test_batch_directory(model_path, args.batch, save_csv=args.csv, include_eyes=args.include_eyes)
        elif args.images:
            # Individual image testing mode
            test_images(model_path, args.images, include_eyes=args.include_eyes)
        else:
            parser.error("--images or --batch required in test mode")

if __name__ == "__main__":
    main()