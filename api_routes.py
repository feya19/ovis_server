"""
FastAPI Routes Module
Contains all REST API endpoints
"""
import json
from fastapi.responses import JSONResponse
import os
import shutil

from datetime import datetime, timedelta
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File, Form, Body, Request
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel
import io
from fastapi.responses import StreamingResponse
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import cm
from reportlab.lib import colors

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


UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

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


@router.post("/upload-jurnal")
async def upload_jurnal(
    request: Request,
    kelas: str = Form(...),
    mapel: str = Form(...),
    jam: int = Form(...),

    tujuanPembelajaran: str = Form(...),
    materiTopikPembelajaran: str = Form(...),
    kegiatanPembelajaran: str = Form(...),
    dimensiProfilPelajarPancasila: str = Form(...),
    createdAt: str = Form(...),
    image: UploadFile | None = File(None),
    video: UploadFile | None = File(None),

    current_user: User = Depends(get_current_active_user),
):
    
    if  current_user is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Authentication access required"
        )
    # --------------------------
    # Simpan file foto
    # --------------------------
    image_path = None
    if image:
        image_path = os.path.join(UPLOAD_FOLDER, image.filename)
        with open(image_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
    # --------------------------
    # Simpan file video
    # --------------------------
    video_path = None
    if video:
        video_path = os.path.join(UPLOAD_FOLDER, video.filename)
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)

    # --------------------------
    # Buat objek jurnal
    # --------------------------
    jurnal_data = {
        "kelas": kelas,
        "mapel": mapel,
        "jam": jam,
        "tujuanPembelajaran": tujuanPembelajaran,
        "materiTopikPembelajaran": materiTopikPembelajaran,
        "kegiatanPembelajaran": kegiatanPembelajaran,
        "dimensiProfilPelajarPancasila": dimensiProfilPelajarPancasila,
        "createdAt": createdAt,
        "image": image_path,
        "video": video_path,
        "createdBy": current_user.username,
    }
    # --------------------------
    # Simpan ke file JSON (APPEND)
    # --------------------------
    DATA_FILE = "uploads/data.json"
    if not os.path.exists(DATA_FILE):
        data = []
    else:
        with open(DATA_FILE, "r") as f:
            data = json.load(f)
    data.append(jurnal_data)
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2)

    # --------------------------
    # Response
    # --------------------------
    return JSONResponse({
        "message": "Jurnal berhasil di-upload!",
        "data": {
            "kelas": kelas,
            "mapel": mapel,
            "jam": jam,
            "tujuanPembelajaran": tujuanPembelajaran,
            "materiTopikPembelajaran": materiTopikPembelajaran,
            "kegiatanPembelajaran": kegiatanPembelajaran,
            "dimensiProfilPelajarPancasila": dimensiProfilPelajarPancasila,
            "createdAt": createdAt,
            # URL media di server, agar bisa ditampilkan di App
            "image_url": image_path,
            "video_url": video_path,
        }
    })


#create an endpoint to get all jurnal data
@router.get("/jurnal")
async def get_all_jurnal(start_date: Optional[str] = None, end_date: Optional[str] = None, current_user: User = Depends(get_current_active_user)):
    DATA_FILE = "uploads/data.json"
    if not os.path.exists(DATA_FILE):
        return JSONResponse({
            "message": "No jurnal data found.",
            "data": []
        })
    with open(DATA_FILE, "r") as f:
        data = json.load(f)
        # Do array filter for matching the current user username

    start_dt = _parse_date(start_date)
    end_dt = _parse_date(end_date)

    filtered = [
        entry for entry in data
        if entry.get("createdBy") == current_user.username
    ]
    filteredData = []
    for entry in filtered[:]:
        created = _parse_date(entry.get("createdAt"))
        if created is None:
            # If we cannot parse, skip the entry
            continue
        if start_dt and created < start_dt:
            continue
        if end_dt and created > end_dt:
            continue
        filteredData.append(entry)
            
    return JSONResponse({
        "message": "Jurnal data retrieved successfully.",
        "data": filteredData
    })



@router.get("/jurnal/pdf")
async def get_jurnal_pdf(start_date: Optional[str] = None, end_date: Optional[str] = None, watermark: str = "", current_user: User = Depends(get_current_active_user)):
    """Generate a PDF of jurnal entries between start_date and end_date (inclusive) with a watermark.
    Header includes print date and pencetak (user) name. Entries are shown as a table.
    """
    DATA_FILE = "uploads/data.json"
    if not os.path.exists(DATA_FILE):
        return JSONResponse({"message": "No jurnal data found.", "data": []})

    with open(DATA_FILE, "r") as f:
        data = json.load(f)

    start_dt = _parse_date(start_date)
    end_dt = _parse_date(end_date)

    filtered = [
        entry for entry in data
        if entry.get("createdBy") == current_user.username
    ]
    filteredData = []
    for entry in filtered[:]:
        created = _parse_date(entry.get("createdAt"))
        if created is None:
            continue
        if start_dt and created < start_dt:
            continue
        if end_dt and created > end_dt:
            continue
        filteredData.append(entry)

    # Create PDF
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4

    # Header: print date and pencetak
    pencetak = current_user.username
    print_date = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    c.setFont("Helvetica-Bold", 13)
    c.drawString(2 * cm, height - 2 * cm, f"Jurnal Report")
    c.setFont("Helvetica", 10)
    c.drawString(2 * cm, height - 2.7 * cm, f"Tanggal Cetak: {print_date}")
    c.drawString(2 * cm, height - 3.4 * cm, f"Pencetak: {pencetak}")
    range_text = ""
    if start_date or end_date:
        range_text = f"Range: {start_date or '...'} - {end_date or '...'}"
        c.drawString(2 * cm, height - 4.1 * cm, range_text)

    y = height - 5.2 * cm
    left = 2 * cm
    row_height = 16
    col_widths = [2*cm, 2*cm, 1.2*cm, 3.5*cm, 3.5*cm, 3.5*cm, 3.5*cm, 2.5*cm, 3*cm]
    columns = [
        ("createdAt", "Tanggal"),
        ("kelas", "Kelas"),
        ("jam", "Jam"),
        ("mapel", "Mapel"),
        ("tujuanPembelajaran", "Tujuan Pembelajaran"),
        ("materiTopikPembelajaran", "Materi/Topik"),
        ("kegiatanPembelajaran", "Kegiatan"),
        ("dimensiProfilPelajarPancasila", "Dimensi Profil"),
        ("createdBy", "Dibuat oleh"),
    ]

    def _draw_watermark():
        c.saveState()
        c.setFillColor(colors.lightgrey)
        c.setFont("Helvetica", 60)
        c.translate(width / 2, height / 2)
        c.rotate(45)
        c.drawCentredString(0, 0, watermark or "Kelompok5")
        c.restoreState()

    def _new_page():
        _draw_watermark()
        c.showPage()
        # redraw table header on new page
        c.setFont("Helvetica-Bold", 13)
        c.drawString(2 * cm, height - 2 * cm, f"Jurnal Report (cont.)")
        c.setFont("Helvetica", 10)
        c.drawString(2 * cm, height - 2.7 * cm, f"Tanggal Cetak: {print_date}")
        c.drawString(2 * cm, height - 3.4 * cm, f"Pencetak: {pencetak}")
        if start_date or end_date:
            c.drawString(2 * cm, height - 4.1 * cm, range_text)
        _draw_table_header()

    def _draw_table_header():
        nonlocal y
        c.setFont("Helvetica-Bold", 10)
        x = left
        for idx, (_, col_name) in enumerate(columns):
            c.drawString(x, y, col_name)
            x += col_widths[idx]
        y -= row_height
        c.setLineWidth(0.5)
        c.setStrokeColor(colors.grey)
        c.line(left, y + row_height, left + sum(col_widths), y + row_height)
        c.line(left, y, left + sum(col_widths), y)

    if not filteredData:
        c.setFont("Helvetica", 12)
        c.drawString(left, y, "No jurnal entries in the specified date range.")
        _draw_watermark()
        c.save()
        buf.seek(0)
        filename = f"jurnal_{start_date or 'all'}_{end_date or 'all'}.pdf"
        return StreamingResponse(buf, media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename=\"{filename}\""})

    _draw_table_header()

    c.setFont("Helvetica", 9)
    for entry in filteredData:
        if y < 3 * cm:
            _new_page()
            y = height - 5.2 * cm
            c.setFont("Helvetica", 9)
        x = left
        for idx, (key, _) in enumerate(columns):
            val = str(entry.get(key, ""))
            # Wrap text if too long for the column
            max_chars = int(col_widths[idx] // 0.18 / cm)  # rough estimate
            lines = []
            while val:
                lines.append(val[:max_chars])
                val = val[max_chars:]
            for line in lines:
                c.drawString(x, y, line)
                y -= 10
                if y < 3 * cm:
                    _new_page()
                    y = height - 5.2 * cm
                    c.setFont("Helvetica", 9)
                    x = left
            x += col_widths[idx]
        y += 10  # restore y after last column
        y -= row_height

    _draw_watermark()
    c.save()
    buf.seek(0)
    filename = f"jurnal_{start_date or 'all'}_{end_date or 'all'}.pdf"
    return StreamingResponse(buf, media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename=\"{filename}\""})

def _parse_date(s: Optional[str]):
    if not s:
        return None
    # Try multiple formats
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            continue
    try:
        return datetime.fromisoformat(s)
    except Exception:
        return None