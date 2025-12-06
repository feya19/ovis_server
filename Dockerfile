# Use Miniconda to allow conda-forge dlib installation (avoids long pip build)
FROM continuumio/miniconda3:latest

SHELL ["bash", "-lc"]
WORKDIR /app

# System deps for OpenCV + downloading
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        bzip2 \
        wget \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements early to leverage Docker build caching
COPY requirements.txt /app/requirements.txt

# Create conda env and install conda packages (dlib + heavy scientific stack)
RUN conda create -n face python=3.10 -y && \
    conda install -n face -c conda-forge -y \
        dlib \
        numpy==2.0.1 \
        scipy \
        scikit-learn \
        pywavelets \
    && conda clean -afy

# Filter out dlib from pip requirements
RUN grep -v -i '^dlib' /app/requirements.txt > /app/requirements_no_dlib.txt || true

# Install remaining pip packages: gradio, opencv-headless, joblib
RUN conda run -n face pip install --no-cache-dir -r /app/requirements_no_dlib.txt

# Activate environment by default
ENV PATH=/opt/conda/envs/face/bin:$PATH
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860
ENV HOME=/home/user

# Download dlib 68 landmark model
RUN wget -q http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 && \
    bzip2 -d shape_predictor_68_face_landmarks.dat.bz2

# Copy your application files
COPY config.py /app/
COPY preprocessing.py /app/
COPY auth.py /app/
COPY classifier.py /app/
COPY api_routes.py /app/
COPY gradio_ui.py /app/
COPY app.py /app/
COPY pipeline_C1.pkl /app/
COPY pipeline_C5.pkl /app/
COPY pipeline_C10.pkl /app/

# Create user
RUN useradd -m -u 1000 user && chown -R user:user /app
USER user

EXPOSE 7860
CMD ["python", "app.py"]
