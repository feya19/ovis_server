"""
FastAPI Routes Module
Contains all REST API endpoints
"""

from datetime import datetime, timedelta
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel

from auth import (
    Token, User, 
    authenticate_user, create_access_token,
    get_current_user, get_current_active_user,
    fake_users_db
)
from config import ACCESS_TOKEN_EXPIRE_MINUTES
from classifier import (
    classify_image_core, decode_base64_image,
    get_model_info, get_api_stats,
    is_model_loaded, is_landmarks_loaded
)

# ---------------------------
# Router
# ---------------------------
router = APIRouter(prefix="/api", tags=["API"])


# ---------------------------
# Pydantic Models
# ---------------------------

class ClassifyRequest(BaseModel):
    image: str  # Base64 encoded image


class ClassifyResponse(BaseModel):
    success: bool
    prediction: Optional[str] = None
    grant_access: bool = False
    confidence: Optional[float] = None
    probabilities: Optional[dict] = None
    error: Optional[str] = None
    processing_time_ms: Optional[float] = None


# ---------------------------
# Health & Info Endpoints
# ---------------------------

@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": is_model_loaded(),
        "dlib_landmarks_loaded": is_landmarks_loaded(),
        "timestamp": datetime.utcnow().isoformat()
    }


@router.get("/model/info")
async def model_info():
    """Get model information"""
    return get_model_info()


# ---------------------------
# Authentication Endpoints
# ---------------------------

class LoginRequest(BaseModel):
    username: str
    password: str


@router.post("/login")
async def login_for_access_token(request: LoginRequest):
    """
    Login to get JWT access token (accepts JSON).
    
    Demo credentials:
    - Username: admin, Password: admin123
    - Username: Hizkia, Password: Hizkia123
    """
    user = authenticate_user(fake_users_db, request.username, request.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}


@router.post("/login/form", response_model=Token)
async def login_for_access_token_form(form_data: OAuth2PasswordRequestForm = Depends()):
    """
    Login to get JWT access token (form data - for Swagger UI).
    
    Demo credentials:
    - Username: admin, Password: admin123
    - Username: Hizkia, Password: Hizkia123
    """
    user = authenticate_user(fake_users_db, form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}


@router.get("/me", response_model=User)
async def read_users_me(current_user: User = Depends(get_current_active_user)):
    """Get current user info (requires authentication)"""
    return current_user


# ---------------------------
# Classification Endpoints
# ---------------------------

@router.post("/classify", response_model=ClassifyResponse)
async def classify_image(
    request: ClassifyRequest,
    current_user: User = Depends(get_current_active_user)
):
    """
    Classify a face image.
    
    - **image**: Base64 encoded image string
    
    Requires authentication with bearer token.
    """
    try:
        # Decode base64 image
        image = decode_base64_image(request.image)
        
        # Classify
        result = classify_image_core(image)
        
        # Add grant_access field
        grant_access = False
        if result.get("success") and result.get("prediction") == current_user.username:
            grant_access = True
        result["grant_access"] = grant_access
        
        return ClassifyResponse(**result)
        
    except ValueError as e:
        return ClassifyResponse(success=False, error=str(e))
    except Exception as e:
        return ClassifyResponse(success=False, error=f"Processing error: {str(e)}")


@router.post("/classify/file", response_model=ClassifyResponse)
async def classify_image_file(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_active_user)
):
    """
    Classify a face image from uploaded file.
    
    - **file**: Image file (JPEG, PNG, etc.)
    
    Requires authentication with bearer token.
    """
    try:
        # Read file contents
        contents = await file.read()
        
        # Convert to numpy array
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return ClassifyResponse(success=False, error="Failed to decode image file")
        
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Classify
        result = classify_image_core(img_rgb)
        
        # Add grant_access field
        grant_access = False
        if result.get("success") and result.get("prediction") == current_user.username:
            grant_access = True
        result["grant_access"] = grant_access
        
        return ClassifyResponse(**result)
        
    except Exception as e:
        return ClassifyResponse(success=False, error=f"Processing error: {str(e)}")


# ---------------------------
# Admin Endpoints
# ---------------------------

@router.get("/admin/stats")
async def get_stats(current_user: User = Depends(get_current_active_user)):
    """Get API statistics (requires admin authentication)"""
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required"
        )
    return get_api_stats()
