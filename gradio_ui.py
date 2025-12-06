"""
Gradio UI Module
Contains Gradio interface definition
"""

import cv2
import gradio as gr

from preprocessing import preprocess_image
from classifier import classify_image_core

# ---------------------------
# Gradio Prediction Functions
# ---------------------------

def predict(image):
    """Main prediction function for Gradio interface"""
    if image is None:
        return "Please upload an image", None, None
    
    try:
        result = classify_image_core(image)
        
        if not result["success"]:
            return f"Error: {result.get('error', 'Unknown error')}", None, None
        
        # For ROI display, we need to preprocess again
        features, roi = preprocess_image(image)
        
        # Create result text
        result_text = f"**Predicted: {result['prediction']}**\n\nConfidence: {result['confidence']:.2%}"
        
        # Convert ROI to displayable format
        roi_display = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB)
        
        return result_text, result["probabilities"], roi_display
        
    except ValueError as e:
        return f"Error: {str(e)}", None, None
    except Exception as e:
        return f"Error processing image: {str(e)}", None, None


def predict_api(image):
    """API endpoint with JSON response (for Gradio API)"""
    if image is None:
        return {"success": False, "error": "No image provided"}
    return classify_image_core(image)


# ---------------------------
# UI Text Content
# ---------------------------

title = "Face Recognition with 2D DWT - PCA - SVM"

description = """
# Kelompok 5 - Face Recognition System
---
### Team Members

| No | Name | NIM |
|:--:|------|-----|
| 12 | **Fahmi Yahya** | 2341720089 |
| 14 | **Fiera Ziadattun Nisa'** | 2341720220 |
| 21 | **Nabeel Nizam** | 2341720155 |
| 23 | **Rafiqo Adib Destarachmad** | 2341720214 |
---
### How to Use
1. Upload a photo containing a face
2. The system will automatically detect, preprocess, and classify
3. View the prediction result and confidence scores
---
"""

api_notes = """
### Pipeline Flow
```
Image → Face Detection → Preprocessing → DWT → PCA → SVM → Result
```
---
### 🚀 REST API Endpoints

This application also exposes custom REST API endpoints!

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/api/health` | GET | ❌ | Health check |
| `/api/login` | POST | ❌ | Get JWT token |
| `/api/me` | GET | ✅ | Get user info |
| `/api/classify` | POST | Optional | Classify (base64) |
| `/api/classify/file` | POST | Optional | Classify (file upload) |
| `/api/admin/stats` | GET | ✅ Admin | API statistics |
| `/api/model/info` | GET | ❌ | Model information |

📖 **API Documentation**: `/api/docs` (Swagger UI) or `/api/redoc` (ReDoc)

---
### Example: REST API Usage

**1. Without Authentication (Public):**
```python
import requests
import base64

# Read and encode image
with open("photo.jpg", "rb") as f:
    img_base64 = base64.b64encode(f.read()).decode()

# Send request
response = requests.post(
    "https://your-space.hf.space/api/classify",
    json={"image": img_base64}
)
print(response.json())
```

**2. With Authentication:**
```python
import requests

# Login first
login_response = requests.post(
    "https://your-space.hf.space/api/login",
    data={"username": "user", "password": "user123"}
)
token = login_response.json()["access_token"]

# Use token for subsequent requests
headers = {"Authorization": f"Bearer {token}"}
response = requests.get(
    "https://your-space.hf.space/api/me",
    headers=headers
)
```

**3. File Upload:**
```python
import requests

with open("photo.jpg", "rb") as f:
    response = requests.post(
        "https://your-space.hf.space/api/classify/file",
        files={"file": f}
    )
print(response.json())
```
---
### Technology Stack

| Step | Method | Description |
|------|--------|-------------|
| 1 | **Face Detection** | dlib HOG + Haar Cascade fallback |
| 2 | **Preprocessing** | GrabCut Background Removal + Retinex Lighting |
| 3 | **Feature Extraction** | 2D Discrete Wavelet Transform (DWT) |
| 4 | **Dimensionality Reduction** | Principal Component Analysis (PCA) |
| 5 | **Classification** | Support Vector Machine (SVM) |
---
"""


# ---------------------------
# Create Gradio Interface
# ---------------------------

def create_gradio_app():
    """Create and return Gradio Blocks interface"""
    with gr.Blocks(title=title) as demo:
        gr.Markdown(f"# {title}")
        gr.Markdown(description)
        
        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(type="numpy", label="📷 Upload Face Image")
                submit_btn = gr.Button("🔍 Classify", variant="primary", size="lg")
            
            with gr.Column(scale=1):
                result_text = gr.Markdown(label="Result")
                prob_label = gr.Label(label="📊 Class Probabilities", num_top_classes=5)
                roi_image = gr.Image(label="🖼️ Processed Face ROI")
        
        # UI endpoint (also accessible as Gradio API at /api/predict)
        submit_btn.click(
            fn=predict,
            inputs=input_image,
            outputs=[result_text, prob_label, roi_image],
            api_name="predict"
        )
        
        gr.Markdown(api_notes)

        # JSON API endpoint (Gradio's built-in)
        api_image = gr.Image(type="numpy", visible=False)
        api_output = gr.JSON(visible=False)
        api_image.change(
            fn=predict_api,
            inputs=api_image,
            outputs=api_output,
            api_name="gradio_classify"
        )
    
    return demo
