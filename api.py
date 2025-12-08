"""
Face Recognition API with 2D DWT - PCA - SVM
Pure FastAPI Implementation for Hugging Face Spaces
"""

import os
import io
import base64
import cv2
import dlib
import numpy as np
import pywt
import joblib
from datetime import datetime, timedelta
from typing import Optional
from scipy.ndimage import gaussian_filter

from fastapi import FastAPI, HTTPException, Depends, File, UploadFile, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import jwt

# ---------------------------
# Configuration
# ---------------------------
DWT_DECOMPOSITION_LEVEL = 2
ROI_SIZE = (128, 128)
USE_ALL_SUBBANDS = True
MODEL_PATH = "pipeline_C5.pkl"
DLIB_LANDMARKS = "shape_predictor_68_face_landmarks.dat"
INCLUDE_EYES = False

# JWT Configuration
SECRET_KEY = os.getenv("SECRET_KEY", "your-secret-key-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# Demo users (replace with database in production)
USERS_DB = {
    "admin": {"password": "admin123", "role": "admin"},
    "Adib": {"password": "Adib123", "role": "user"},
    "Ashrul": {"password": "Ashrul123", "role": "user"},
    "Fabian": {"password": "Fabian123", "role": "user"},
    "Fiera": {"password": "Fiera123", "role": "user"},
    "Luqman": {"password": "Luqman123", "role": "user"},
    "Rifqi": {"password": "Rifqi123", "role": "user"},
    "Valentina": {"password": "Valentina123", "role": "user"},
    "Adri": {"password": "Adri123", "role": "user"},
    "Dika": {"password": "Dika123", "role": "user"},
    "Ferdyan": {"password": "Ferdyan123", "role": "user"},
    "Hizkia": {"password": "Hizkia123", "role": "user"},
    "Nabel": {"password": "Nabel123", "role": "user"},
    "Satria": {"password": "Satria123", "role": "user"},
    "Zaki": {"password": "Zaki123", "role": "user"},
}

# ---------------------------
# Initialize FastAPI
# ---------------------------
app = FastAPI(
    title="Face Recognition API",
    description="Face Recognition with 2D DWT - PCA - SVM | Kelompok 5",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

security = HTTPBearer(auto_error=False)

# ---------------------------
# Pydantic Models
# ---------------------------
class LoginRequest(BaseModel):
    username: str
    password: str

class LoginResponse(BaseModel):
    success: bool
    access_token: Optional[str] = None
    token_type: str = "bearer"
    expires_in: int = ACCESS_TOKEN_EXPIRE_MINUTES * 60
    message: Optional[str] = None

class ClassifyRequest(BaseModel):
    image_base64: str

class ClassifyResponse(BaseModel):
    success: bool
    prediction: Optional[str] = None
    grant_access: bool = False
    confidence: Optional[float] = None
    probabilities: Optional[dict] = None
    error: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    timestamp: str

class UserInfo(BaseModel):
    username: str
    role: str

# ---------------------------
# Initialize detectors
# ---------------------------
if os.path.exists(DLIB_LANDMARKS):
    shape_predictor = dlib.shape_predictor(DLIB_LANDMARKS)
    print(f"[OK] Loaded {DLIB_LANDMARKS}")
else:
    print(f"[WARN] Missing {DLIB_LANDMARKS}. Will use Haar Cascade only.")
    shape_predictor = None

hog_detector = dlib.get_frontal_face_detector()
haar_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ---------------------------
# Load ML Model
# ---------------------------
print("Loading model...")
try:
    data = joblib.load(MODEL_PATH)
    pipeline = data["pipeline"]
    metadata = data.get("metadata", {})
    MODEL_LOADED = True
    print(f"Model loaded successfully!")
    print(f"Training accuracy: {metadata.get('holdout_acc', 0)*100:.2f}%")
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    pipeline = None
    metadata = {}
    MODEL_LOADED = False

# ---------------------------
# Preprocessing Functions
# ---------------------------
def retinex_single_scale(img, sigma):
    blurred = gaussian_filter(img.astype(float) + 1.0, sigma=sigma)
    retinex = np.log10(img.astype(float) + 1.0) - np.log10(blurred)
    return retinex

def multi_scale_retinex(img_gray, scales=[15, 80, 250]):
    retinex = np.zeros_like(img_gray, dtype=float)
    for sigma in scales:
        retinex += retinex_single_scale(img_gray, sigma)
    retinex = retinex / len(scales)
    retinex = (retinex - retinex.min()) / (retinex.max() - retinex.min() + 1e-6)
    return (retinex * 255).astype(np.uint8)

def advanced_lighting_normalize(img_gray):
    msr = multi_scale_retinex(img_gray)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return clahe.apply(msr)

def remove_background_grabcut(img_bgr, face_rect):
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
        return np.clip(result, 0, 255).astype(np.uint8)
    except:
        return img_bgr

def detect_face_multi_scale(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dets = hog_detector(gray, 1)
    if len(dets) > 0:
        rect = dets[0]
        return (rect.left(), rect.top(), rect.width(), rect.height())
    
    faces = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    if len(faces) == 0:
        raise ValueError("No face detected in the image")
    return tuple(max(faces, key=lambda r: r[2] * r[3]))

def get_facial_landmarks(img_gray, face_rect):
    if shape_predictor is None:
        return None
    x, y, w, h = face_rect
    rect = dlib.rectangle(x, y, x + w, y + h)
    try:
        shape = shape_predictor(img_gray, rect)
        return np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)])
    except:
        return None

def align_face(img_bgr, landmarks):
    if landmarks is None or len(landmarks) < 48:
        return img_bgr, 0.0
    left_eye = np.mean(landmarks[36:42], axis=0)
    right_eye = np.mean(landmarks[42:48], axis=0)
    angle = np.degrees(np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]))
    h, w = img_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(img_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), angle

def crop_lower_face_enhanced(img_bgr, landmarks, include_eyes=False):
    if landmarks is None or len(landmarks) < 68:
        h, w = img_bgr.shape[:2]
        top = int(h * 0.2) if include_eyes else int(h * 0.4)
        roi = img_bgr[top:, :]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return cv2.resize(roi_gray, ROI_SIZE, interpolation=cv2.INTER_AREA)
    
    nose_tip, chin = landmarks[29], landmarks[8]
    jaw_left, jaw_right = landmarks[3], landmarks[13]
    mouth_left, mouth_right = landmarks[48], landmarks[54]
    
    if include_eyes:
        eyebrow_left, eyebrow_right = landmarks[17], landmarks[26]
        top = max(0, int(min(eyebrow_left[1], eyebrow_right[1]) - (chin[1] - nose_tip[1]) * 0.3))
    else:
        top = int(nose_tip[1])
    
    left = int(jaw_left[0] * 0.6 + mouth_left[0] * 0.4)
    right = int(jaw_right[0] * 0.6 + mouth_right[0] * 0.4)
    bottom = int(chin[1])
    
    if left >= right or top >= bottom:
        h, w = img_bgr.shape[:2]
        top = int(h * 0.2) if include_eyes else int(h * 0.4)
        roi = img_bgr[top:, :]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return cv2.resize(roi_gray, ROI_SIZE, interpolation=cv2.INTER_AREA)
    
    h_img, w_img = img_bgr.shape[:2]
    width, height = right - left, bottom - top
    left = max(0, left - int(width * 0.1))
    right = min(w_img, right + int(width * 0.1))
    top = max(0, top - int(height * 0.05))
    bottom = min(h_img, bottom + int(height * 0.08))
    
    roi = img_bgr[top:bottom, left:right]
    if roi.size == 0:
        h, w = img_bgr.shape[:2]
        roi = img_bgr[int(h * 0.4):, :]
    
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.resize(roi_gray, ROI_SIZE, interpolation=cv2.INTER_AREA)

def extract_dwt_features(roi_gray):
    arr = roi_gray.astype(np.float32) / 255.0
    coeffs = pywt.wavedec2(arr, wavelet='haar', level=DWT_DECOMPOSITION_LEVEL)
    all_coeffs = []
    for coeff in coeffs:
        if isinstance(coeff, tuple):
            all_coeffs.extend(coeff)
        else:
            all_coeffs.append(coeff)
    return np.concatenate([c.flatten() for c in all_coeffs])

def preprocess_image(image):
    """Complete preprocessing pipeline"""
    if image is None:
        raise ValueError("No image provided")
    
    if not isinstance(image, np.ndarray):
        image = np.array(image)
    
    # Convert to uint8 if needed
    if image.dtype != np.uint8:
        if image.dtype in [np.float32, np.float64]:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
    
    # Handle channels
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif len(image.shape) == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    face_rect = detect_face_multi_scale(image)
    img_no_bg = remove_background_grabcut(image, face_rect)
    gray = cv2.cvtColor(img_no_bg, cv2.COLOR_BGR2GRAY)
    gray_normalized = advanced_lighting_normalize(gray)
    landmarks = get_facial_landmarks(gray_normalized, face_rect)
    img_processed = cv2.cvtColor(gray_normalized, cv2.COLOR_GRAY2BGR)
    img_aligned, angle = align_face(img_processed, landmarks)
    
    if landmarks is not None and angle != 0:
        h, w = img_processed.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        landmarks_homog = np.hstack([landmarks, np.ones((landmarks.shape[0], 1))])
        landmarks = (M @ landmarks_homog.T).T
    
    roi = crop_lower_face_enhanced(img_aligned, landmarks, include_eyes=INCLUDE_EYES)
    features = extract_dwt_features(roi)
    return features, roi

# ---------------------------
# JWT Helpers
# ---------------------------
def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if credentials is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if username is None:
            raise HTTPException(status_code=401, detail="Invalid token")
        return UserInfo(username=username, role=payload.get("role", "user"))
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid token")

def optional_auth(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Optional authentication - returns None if no token provided"""
    if credentials is None:
        return None
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        return UserInfo(username=payload.get("sub"), role=payload.get("role", "user"))
    except:
        return None

# ---------------------------
# API Endpoints
# ---------------------------

@app.get("/", tags=["Root"])
async def root():
    """API Root - Welcome message"""
    return {
        "message": "Face Recognition API - Kelompok 5",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "health": "/api/health",
            "login": "/api/login",
            "classify": "/api/classify",
            "classify_file": "/api/classify/file",
            "me": "/api/me"
        }
    }

@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if MODEL_LOADED else "unhealthy",
        model_loaded=MODEL_LOADED,
        timestamp=datetime.utcnow().isoformat()
    )

@app.post("/api/login", response_model=LoginResponse, tags=["Authentication"])
async def login(request: LoginRequest):
    """Login endpoint - returns JWT token"""
    user = USERS_DB.get(request.username)
    if not user or user["password"] != request.password:
        return LoginResponse(success=False, message="Invalid username or password")
    
    access_token = create_access_token(
        data={"sub": request.username, "role": user["role"]},
        expires_delta=timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    return LoginResponse(
        success=True,
        access_token=access_token,
        message="Login successful"
    )

@app.get("/api/me", tags=["Authentication"])
async def get_current_user(user: UserInfo = Depends(verify_token)):
    """Get current user info (requires authentication)"""
    return {"username": user.username, "role": user.role}

@app.post("/api/classify", response_model=ClassifyResponse, tags=["Classification"])
async def classify_base64(request: ClassifyRequest, user: UserInfo = Depends(verify_token)):
    """
    Classify face from base64 encoded image.
    Requires authentication with bearer token.
    """
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Decode base64 image
        image_data = base64.b64decode(request.image_base64)
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return ClassifyResponse(success=False, error="Failed to decode image")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Preprocess and extract features
        features, roi = preprocess_image(image)
        
        # Predict
        scaler = pipeline.named_steps["scaler"]
        pca = pipeline.named_steps["pca"]
        svc = pipeline.named_steps["svc"]
        
        feat_scaled = scaler.transform([features])
        feat_pca = pca.transform(feat_scaled)
        prediction = svc.predict(feat_pca)[0]
        probabilities = svc.predict_proba(feat_pca)[0]
        
        classes = svc.classes_
        prob_dict = {str(cls): round(float(prob), 4) for cls, prob in zip(classes, probabilities)}
        
        grant_access = False
        if prediction == user.username:
            grant_access = True

        return ClassifyResponse(
            success=True,
            prediction=str(prediction),
            grant_access=grant_access,
            confidence=round(float(probabilities.max()), 4),
            probabilities=prob_dict
        )
        
    except ValueError as e:
        return ClassifyResponse(success=False, error=str(e))
    except Exception as e:
        return ClassifyResponse(success=False, error=f"Processing error: {str(e)}")

@app.post("/api/classify/file", response_model=ClassifyResponse, tags=["Classification"])
async def classify_file(file: UploadFile = File(...), user: UserInfo = Depends(verify_token)):
    """
    Classify face from uploaded image file.
    Requires authentication with bearer token.
    """
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Read file
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return ClassifyResponse(success=False, error="Failed to decode image")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Preprocess and extract features
        features, roi = preprocess_image(image)
        
        # Predict
        scaler = pipeline.named_steps["scaler"]
        pca = pipeline.named_steps["pca"]
        svc = pipeline.named_steps["svc"]
        
        feat_scaled = scaler.transform([features])
        feat_pca = pca.transform(feat_scaled)
        prediction = svc.predict(feat_pca)[0]
        probabilities = svc.predict_proba(feat_pca)[0]
        
        classes = svc.classes_
        prob_dict = {str(cls): round(float(prob), 4) for cls, prob in zip(classes, probabilities)}
        
        grant_access = False
        if prediction == user.username:
            grant_access = True

        return ClassifyResponse(
            success=True,
            prediction=str(prediction),
            grant_access=grant_access,
            confidence=round(float(probabilities.max()), 4),
            probabilities=prob_dict
        )
        
    except ValueError as e:
        return ClassifyResponse(success=False, error=str(e))
    except Exception as e:
        return ClassifyResponse(success=False, error=f"Processing error: {str(e)}")

# ---------------------------
# Protected Endpoints Example
# ---------------------------

@app.get("/api/admin/stats", tags=["Admin"])
async def admin_stats(user: UserInfo = Depends(verify_token)):
    """Get admin statistics (requires authentication)"""
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    
    return {
        "model_loaded": MODEL_LOADED,
        "model_accuracy": metadata.get("holdout_acc", 0),
        "classes": list(pipeline.named_steps["svc"].classes_) if MODEL_LOADED else [],
        "pca_components": pipeline.named_steps["pca"].n_components_ if MODEL_LOADED else 0
    }

# ---------------------------
# Run Server
# ---------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
