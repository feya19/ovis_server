"""
Face Recognition with 2D DWT - PCA - SVM
Main Application Entry Point

Combines Gradio UI + FastAPI REST API
"""

import uvicorn
import gradio as gr
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from config import HOST, PORT
from api_routes import router as api_router
from gradio_ui import create_gradio_app

# ---------------------------
# FastAPI Application
# ---------------------------

app = FastAPI(
    title="Face Recognition API",
    description="Face Recognition with 2D DWT - PCA - SVM by Kelompok 5",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router)

# Mount static files for uploads
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# ---------------------------
# Mount Gradio UI
# ---------------------------

demo = create_gradio_app()
app = gr.mount_gradio_app(app, demo, path="/")

# ---------------------------
# Main Entry Point
# ---------------------------

if __name__ == "__main__":
    print("=" * 50)
    print("Face Recognition - Kelompok 5")
    print("=" * 50)
    print(f"🌐 Gradio UI:    http://localhost:{PORT}/")
    print(f"📖 API Docs:     http://localhost:{PORT}/api/docs")
    print(f"📖 ReDoc:        http://localhost:{PORT}/api/redoc")
    print(f"❤️  Health:       http://localhost:{PORT}/api/health")
    print("=" * 50)
    uvicorn.run(app, host=HOST, port=PORT)
