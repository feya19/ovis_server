"""
FastAPI Routes Module
Contains all REST API endpoints
"""
import json
from fastapi.responses import JSONResponse
import os
import shutil

from datetime import datetime, timedelta, timezone

# UTC+7 timezone (WIB - Waktu Indonesia Barat)
WIB = timezone(timedelta(hours=7))
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File, Form, Body, Request
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel
import io
from fastapi.responses import StreamingResponse
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfgen import canvas
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.pdfbase.pdfmetrics import stringWidth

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
        "timestamp": datetime.now(WIB).isoformat()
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
        safe_filename = f"{current_user.username}_{image.filename}"
        image_path = os.path.join(UPLOAD_FOLDER, safe_filename)
        with open(image_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
    # --------------------------
    # Simpan file video
    # --------------------------
    video_path = None
    if video:
        safe_filename = f"{current_user.username}_{video.filename}"
        video_path = os.path.join(UPLOAD_FOLDER, safe_filename)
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
        # Format createdAt to Indonesian format
        entry_copy = entry.copy()
        entry_copy["formattedCreatedAt"] = _format_date_indonesian(created)
        filteredData.append(entry_copy)

    if (len(filteredData) > 0):
        filteredData = sorted(filteredData, key=lambda x: _parse_date(x.get("createdAt")), reverse=True)

    return JSONResponse({
        "message": "Jurnal data retrieved successfully.",
        "data": filteredData
    })



@router.get("/jurnal/pdf")
async def get_jurnal_pdf(start_date: Optional[str] = None, end_date: Optional[str] = None, watermark: str = "", current_user: User = Depends(get_current_active_user)):
    """Generate a PDF of jurnal entries between start_date and end_date (inclusive).
    Header includes print date and pencetak (user) name. Entries are shown as a table.
    """
    DATA_FILE = "uploads/data.json"
    if not os.path.exists(DATA_FILE):
        return JSONResponse({"message": "No jurnal data found.", "data": []})

    with open(DATA_FILE, "r") as f:
        data = json.load(f)

    if (end_date is None):
        end_date = datetime.now()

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
        # Format createdAt to Indonesian format
        entry["formattedCreatedAt"] = _format_date_indonesian(created)
        filteredData.append(entry)

        # Create PDF with landscape orientation for better table fit
        buf = io.BytesIO()
        page_size = landscape(A4)
        c = canvas.Canvas(buf, pagesize=page_size)
        width, height = page_size

        # Header: print date and pencetak
        pencetak = current_user.username
        print_date = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")

    if (len(filteredData) == 0):
        return JSONResponse({"message": "No jurnal data found for the specified date range.", "data": []}, 404)

    filteredData = sorted(filteredData, key=lambda x: _parse_date(x.get("createdAt")), reverse=True)

    def _draw_header(is_continuation=False):
        c.setFont("Helvetica-Bold", 14)
        title = "Rekap Jurnal (lanjutan)" if is_continuation else "Rekap Jurnal"
        c.drawString(1.5 * cm, height - 1.5 * cm, title)
        c.setFont("Helvetica", 9)
        c.drawString(1.5 * cm, height - 2.1 * cm, f"Tanggal Cetak: {print_date}")
        c.drawString(1.5 * cm, height - 2.6 * cm, f"Pencetak: {pencetak}")
        info_y = height - 3.1 * cm
        if start_date:
            c.drawString(1.5 * cm, info_y, f"Periode: {start_date}")
            if end_date:
                c.drawString(6 * cm, info_y, f"s/d {end_date}")

    _draw_header()

    # Table layout: fit to landscape A4 with margins
    left = 1.5 * cm
    right_margin = 1.5 * cm
    table_width = width - left - right_margin
    padding = 0.15 * cm
    line_height = 0.32 * cm
    font_size = 7
    header_font_size = 8

    # Define columns with better proportions for landscape
    columns = [
        ("formattedCreatedAt", "Tanggal", 0.12),
        ("kelas", "Kelas", 0.06),
        ("jam", "Jam", 0.04),
        ("mapel", "Mapel", 0.08),
        ("tujuanPembelajaran", "Tujuan Pembelajaran", 0.17),
        ("materiTopikPembelajaran", "Materi/Topik", 0.17),
        ("kegiatanPembelajaran", "Kegiatan", 0.17),
        ("dimensiProfilPelajarPancasila", "Dimensi Pancasila", 0.13),
        ("createdBy", "Pembuat", 0.06),
    ]
    col_widths = [w * table_width for _, _, w in columns]
    y = height - 3.6 * cm

    def _wrap_text_improved(text, max_width_pt, font_name="Helvetica", f_size=7):
        """Wrap text with character-level breaking for long words."""
        text = str(text).strip()
        if not text:
            return [""]
        
        effective_width = max_width_pt - (2 * padding)
        lines = []
        
        for paragraph in text.split('\n'):
            words = paragraph.split()
            if not words:
                lines.append("")
                continue
                
            current_line = ""
            for word in words:
                test_line = f"{current_line} {word}".strip() if current_line else word
                if stringWidth(test_line, font_name, f_size) <= effective_width:
                    current_line = test_line
                else:
                    if current_line:
                        lines.append(current_line)
                    # Check if single word is too long - break it
                    if stringWidth(word, font_name, f_size) > effective_width:
                        # Break word character by character
                        broken = ""
                        for char in word:
                            if stringWidth(broken + char, font_name, f_size) <= effective_width:
                                broken += char
                            else:
                                if broken:
                                    lines.append(broken)
                                broken = char
                        current_line = broken
                    else:
                        current_line = word
            if current_line:
                lines.append(current_line)
        
        return lines if lines else [""]

    def _draw_cell_background(x, y_top, w, h, color):
        """Draw cell background."""
        c.setFillColor(color)
        c.rect(x, y_top - h, w, h, fill=1, stroke=0)

    def _draw_cell_borders(x_start, y_top, y_bottom, col_widths_list):
        """Draw clean borders for the table."""
        c.setLineWidth(0.5)
        c.setStrokeColor(colors.Color(0.4, 0.4, 0.4))
        
        # Draw all vertical lines
        x = x_start
        for i in range(len(col_widths_list) + 1):
            c.line(x, y_top, x, y_bottom)
            if i < len(col_widths_list):
                x += col_widths_list[i]
        
        # Draw horizontal lines
        c.line(x_start, y_top, x_start + sum(col_widths_list), y_top)
        c.line(x_start, y_bottom, x_start + sum(col_widths_list), y_bottom)

    def _draw_table_header():
        nonlocal y
        header_height = 0.6 * cm
        y_start = y
        
        # Draw header background
        c.setFillColor(colors.Color(0.6, 0.6, 0.6))
        c.rect(left, y - header_height, sum(col_widths), header_height, fill=1, stroke=0)
        
        # Draw header text
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", header_font_size)
        x = left
        for idx, (_, col_name, _) in enumerate(columns):
            # Center text in cell
            text_width = stringWidth(col_name, "Helvetica-Bold", header_font_size)
            x_centered = x + (col_widths[idx] - text_width) / 2
            c.drawString(x_centered, y - 0.4 * cm, col_name)
            x += col_widths[idx]
        
        y -= header_height
        _draw_cell_borders(left, y_start, y, col_widths)
        c.setFillColor(colors.black)

    def _new_page():
        nonlocal y
        c.showPage()
        _draw_header(is_continuation=True)
        y = height - 3.6 * cm
        _draw_table_header()

    if not filteredData:
        c.setFont("Helvetica", 12)
        c.drawString(left, y - 1 * cm, "Tidak ada data jurnal dalam rentang tanggal yang ditentukan.")
        c.save()
        buf.seek(0)
        filename = f"jurnal_{start_date or 'all'}_{end_date or 'all'}.pdf"
        return StreamingResponse(buf, media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename=\"{filename}\""})

    _draw_table_header()

    row_num = 0
    for entry in filteredData:
        # Calculate row height needed
        row_lines = []
        max_lines = 1
        for idx, (key, _, _) in enumerate(columns):
            val = str(entry.get(key, ""))
            lines = _wrap_text_improved(val, col_widths[idx], "Helvetica", font_size)
            row_lines.append(lines)
            max_lines = max(max_lines, len(lines))
        
        row_height = max(max_lines * line_height + 0.2 * cm, 0.5 * cm)
        
        # Check if we need a new page
        if y - row_height < 1.5 * cm:
            _new_page()
        
        y_start = y
        
        # Alternating row background
        if row_num % 2 == 0:
            bg_color = colors.Color(0.95, 0.95, 0.95)
        else:
            bg_color = colors.white
        c.setFillColor(bg_color)
        c.rect(left, y - row_height, sum(col_widths), row_height, fill=1, stroke=0)
        
        # Draw cell content
        c.setFillColor(colors.black)
        c.setFont("Helvetica", font_size)
        x = left
        for idx, lines in enumerate(row_lines):
            y_text = y - 0.25 * cm
            for line in lines:
                c.drawString(x + padding, y_text, line)
                y_text -= line_height
            x += col_widths[idx]
        
        y -= row_height
        _draw_cell_borders(left, y_start, y, col_widths)
        row_num += 1

    # Footer with page number
    c.setFont("Helvetica", 8)
    c.setFillColor(colors.grey)
    c.drawRightString(width - 1.5 * cm, 1 * cm, f"Halaman 1")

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


def _format_date_indonesian(dt: Optional[datetime]) -> str:
    """Format datetime to Indonesian: Hari, dd Bulan YYYY"""
    if not dt:
        return ""
    
    days = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
    months = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", 
            "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
    
    day_time = dt.strftime("%H:%M")
    day_name = days[dt.weekday()]
    month_name = months[dt.month - 1]
    return f"{day_name}, {dt.day:02d} {month_name} {dt.year}, {day_time}"