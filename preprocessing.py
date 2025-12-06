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
# Dlib Compatibility Helper
# ---------------------------

def ensure_dlib_compatible(img):
    """Ensure image is compatible with dlib (8-bit, contiguous array)"""
    if img is None:
        return img
    
    # Ensure uint8
    if img.dtype != np.uint8:
        if img.dtype in [np.float32, np.float64]:
            img = (img * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
    
    # Ensure contiguous array (important for dlib in Docker)
    if not img.flags['C_CONTIGUOUS']:
        img = np.ascontiguousarray(img)
    
    return img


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
    # Multi-scale Retinex
    msr = multi_scale_retinex(img_gray)
    
    # Adaptive CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(msr)
    
    return enhanced


# ---------------------------
# Background Removal
# ---------------------------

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


# ---------------------------
# Face Detection
# ---------------------------

def detect_face_multi_scale(img_bgr):
    """Multi-scale face detection with quality filtering"""
    # Ensure dlib compatibility
    img_bgr = ensure_dlib_compatible(img_bgr)
    
    # Validate input
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Invalid input image")
    
    # Convert to grayscale for face detection
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # CRITICAL: Ensure grayscale is uint8 and contiguous for dlib
    gray = np.ascontiguousarray(gray, dtype=np.uint8)
    
    # Verify image format
    print(f"[DEBUG] Image for dlib - dtype: {gray.dtype}, shape: {gray.shape}, contiguous: {gray.flags['C_CONTIGUOUS']}")
    
    # Try dlib HOG detector first
    try:
        dets = hog_detector(gray, 1)
        if len(dets) > 0:
            rect = dets[0]
            face_rect = (rect.left(), rect.top(), rect.width(), rect.height())
            confidence = 1.0
            print(f"[DEBUG] dlib HOG detected face at: {face_rect}")
            return face_rect, confidence
    except Exception as e:
        print(f"[WARN] dlib HOG failed: {e}, falling back to Haar")
    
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
    print(f"[DEBUG] Haar detected face at: {face_rect}")
    
    return face_rect, confidence


# ---------------------------
# Facial Landmarks
# ---------------------------

def get_facial_landmarks(img_gray, face_rect):
    """Get 68 facial landmarks using dlib"""
    if shape_predictor is None:
        print("[DEBUG] No shape predictor available")
        return None
    
    # CRITICAL: Ensure grayscale is uint8 and contiguous for dlib
    img_gray = np.ascontiguousarray(img_gray, dtype=np.uint8)
    
    print(f"[DEBUG] Landmarks input - dtype: {img_gray.dtype}, shape: {img_gray.shape}, contiguous: {img_gray.flags['C_CONTIGUOUS']}")
    
    x, y, w, h = face_rect
    rect = dlib.rectangle(x, y, x + w, y + h)
    
    try:
        shape = shape_predictor(img_gray, rect)
        landmarks = [(shape.part(i).x, shape.part(i).y) for i in range(68)]
        print(f"[DEBUG] Landmarks detected: {len(landmarks)} points")
        return np.array(landmarks)
    except Exception as e:
        print(f"[DEBUG] Landmark detection failed: {e}")
        return None


# ---------------------------
# Face Alignment
# ---------------------------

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


# ---------------------------
# Face Cropping
# ---------------------------

def crop_lower_face_enhanced(img_bgr, landmarks, include_eyes=False):
    """Enhanced lower face cropping with landmarks, optionally including eyes"""
    h_orig, w_orig = img_bgr.shape[:2]
    
    if landmarks is None or len(landmarks) < 68:
        # Fallback: use bottom 60% of image or adjust for eyes
        h, w = img_bgr.shape[:2]
        if include_eyes:
            top = int(h * 0.2)  # Include more from top for eyes
        else:
            top = int(h * 0.4)
        roi = img_bgr[top:, :]
        print(f"[DEBUG] No landmarks, using fallback crop: top={top}, shape={roi.shape}")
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
    
    print(f"[DEBUG] Landmark crop - left={left}, right={right}, top={top}, bottom={bottom}, image_size={h_orig}x{w_orig}")
    
    # Safety checks
    if left >= right or top >= bottom:
        h, w = img_bgr.shape[:2]
        if include_eyes:
            top = int(h * 0.2)
        else:
            top = int(h * 0.4)
        roi = img_bgr[top:, :]
        print(f"[DEBUG] Invalid bounds, using fallback")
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
    
    print(f"[DEBUG] After margins - left={left}, right={right}, top={top}, bottom={bottom}")
    
    roi = img_bgr[top:bottom, left:right]
    if roi.size == 0:
        h, w = img_bgr.shape[:2]
        if include_eyes:
            top = int(h * 0.2)
        else:
            top = int(h * 0.4)
        roi = img_bgr[top:, :]
        print(f"[DEBUG] Empty ROI, using fallback")
    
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
    
    # Get landmarks early for precise background removal
    gray_temp = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    landmarks = get_facial_landmarks(gray_temp, face_rect)
    
    # Remove background using landmark-based masking
    img_no_bg = remove_background_grabcut(img_bgr, face_rect, landmarks)
    
    # Convert to grayscale and normalize lighting (Retinex + CLAHE)
    gray = cv2.cvtColor(img_no_bg, cv2.COLOR_BGR2GRAY)
    gray_normalized = advanced_lighting_normalize(gray)
    
    # Update landmarks on normalized image if needed
    if landmarks is None:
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


# ---------------------------
# Augmentation Functions (for training)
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
# Glasses Detection & Handling
# ---------------------------

def detect_glasses(img_gray, landmarks):
    """
    Detect if a person is wearing glasses based on edge detection in the eye region.
    
    Args:
        img_gray: Grayscale image
        landmarks: 68 facial landmarks from dlib
    
    Returns:
        has_glasses: Boolean indicating if glasses are detected
        glasses_mask: Binary mask of detected glasses region (or None)
    """
    if landmarks is None or len(landmarks) < 48:
        return False, None
    
    # Eye landmarks
    left_eye = landmarks[36:42]
    right_eye = landmarks[42:48]
    
    # Get bounding box around both eyes with margin for glasses frame
    all_eye_pts = np.vstack([left_eye, right_eye])
    min_x = int(np.min(all_eye_pts[:, 0]))
    max_x = int(np.max(all_eye_pts[:, 0]))
    min_y = int(np.min(all_eye_pts[:, 1]))
    max_y = int(np.max(all_eye_pts[:, 1]))
    
    # Expand region to include glasses frames
    eye_height = max_y - min_y
    eye_width = max_x - min_x
    margin_y = int(eye_height * 0.8)
    margin_x = int(eye_width * 0.3)
    
    h, w = img_gray.shape[:2]
    roi_y1 = max(0, min_y - margin_y)
    roi_y2 = min(h, max_y + margin_y)
    roi_x1 = max(0, min_x - margin_x)
    roi_x2 = min(w, max_x + margin_x)
    
    eye_roi = img_gray[roi_y1:roi_y2, roi_x1:roi_x2]
    
    if eye_roi.size == 0:
        return False, None
    
    # Edge detection to find glasses frames
    edges = cv2.Canny(eye_roi, 50, 150)
    
    # Apply morphological operations to connect edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)
    
    # Calculate edge density - glasses frames create more horizontal edges
    edge_density = np.sum(edges > 0) / edges.size
    
    # Analyze horizontal edge patterns (glasses frames are typically horizontal)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    horizontal_edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)
    horizontal_density = np.sum(horizontal_edges > 0) / edges.size
    
    # Glasses detection heuristic:
    # - High edge density in eye region
    # - Significant horizontal edge patterns
    has_glasses = edge_density > 0.08 and horizontal_density > 0.02
    
    # Create full-size mask if glasses detected
    glasses_mask = None
    if has_glasses:
        glasses_mask = np.zeros_like(img_gray)
        # Mark the glasses region
        glasses_mask[roi_y1:roi_y2, roi_x1:roi_x2] = edges
    
    return has_glasses, glasses_mask


def handle_glasses_occlusion(img_gray, landmarks, method='inpaint'):
    """
    Handle glasses occlusion by reducing its impact on feature extraction.
    
    Args:
        img_gray: Grayscale image
        landmarks: 68 facial landmarks from dlib
        method: 'inpaint' - inpaint glasses region
                'blur' - blur glasses region to reduce edge artifacts
                'weight' - reduce weight of glasses region (returns mask)
    
    Returns:
        processed_img: Image with glasses occlusion handled
        glasses_detected: Boolean indicating if glasses were detected
    """
    has_glasses, glasses_mask = detect_glasses(img_gray, landmarks)
    
    if not has_glasses or glasses_mask is None:
        return img_gray, False
    
    processed = img_gray.copy()
    
    if method == 'inpaint':
        # Inpaint the glasses region to remove frame artifacts
        # Dilate mask slightly for better inpainting
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        inpaint_mask = cv2.dilate(glasses_mask, kernel, iterations=2)
        inpaint_mask = (inpaint_mask > 0).astype(np.uint8) * 255
        
        # Use Telea inpainting algorithm
        processed = cv2.inpaint(processed, inpaint_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        
    elif method == 'blur':
        # Apply strong blur to glasses region to reduce edge artifacts
        if landmarks is not None and len(landmarks) >= 48:
            left_eye = landmarks[36:42]
            right_eye = landmarks[42:48]
            all_eye_pts = np.vstack([left_eye, right_eye])
            
            min_x = int(np.min(all_eye_pts[:, 0]))
            max_x = int(np.max(all_eye_pts[:, 0]))
            min_y = int(np.min(all_eye_pts[:, 1]))
            max_y = int(np.max(all_eye_pts[:, 1]))
            
            eye_height = max_y - min_y
            eye_width = max_x - min_x
            margin_y = int(eye_height * 0.6)
            margin_x = int(eye_width * 0.2)
            
            h, w = processed.shape[:2]
            y1 = max(0, min_y - margin_y)
            y2 = min(h, max_y + margin_y)
            x1 = max(0, min_x - margin_x)
            x2 = min(w, max_x + margin_x)
            
            # Apply Gaussian blur to glasses region
            roi = processed[y1:y2, x1:x2]
            blurred_roi = cv2.GaussianBlur(roi, (15, 15), 0)
            
            # Blend blurred region with original using soft mask
            mask = np.zeros((y2-y1, x2-x1), dtype=np.float32)
            cv2.ellipse(mask, 
                       ((x2-x1)//2, (y2-y1)//2),
                       ((x2-x1)//2, (y2-y1)//2),
                       0, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (21, 21), 0)
            
            processed[y1:y2, x1:x2] = (blurred_roi * mask + roi * (1 - mask)).astype(np.uint8)
    
    return processed, True


# ---------------------------
# Training Preprocessing Pipeline (with augmentation)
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
    
    # Remove background
    img_no_bg = remove_background_grabcut(img, face_rect)
    
    # Convert to grayscale and normalize lighting
    gray = cv2.cvtColor(img_no_bg, cv2.COLOR_BGR2GRAY)
    gray_normalized = advanced_lighting_normalize(gray)
    
    # Get landmarks for glasses detection and alignment
    landmarks = get_facial_landmarks(gray_normalized, face_rect)
    
    # Handle glasses occlusion if eyes are included
    glasses_detected = False
    if include_eyes and landmarks is not None:
        gray_normalized, glasses_detected = handle_glasses_occlusion(
            gray_normalized, landmarks, method='inpaint'
        )
    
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
        try:
            import matplotlib.pyplot as plt
            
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
                
                glasses_title = "Lighting Norm" + (" (glasses handled)" if glasses_detected else "")
                axs[0, 2].imshow(gray_normalized, cmap='gray')
                axs[0, 2].set_title(glasses_title)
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
        except ImportError:
            print("matplotlib not available for visualization")
    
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
