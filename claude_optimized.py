# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 1. Notebook Setup & Imports

# %%
# Global imports, plotting defaults, and path configuration

import os

import random

from pathlib import Path

from collections import defaultdict, Counter



import cv2

import dlib

import h5py

import joblib

import matplotlib.pyplot as plt

import numpy as np

import pandas as pd

import pywt

import seaborn as sns



from sklearn.decomposition import PCA

from sklearn.metrics import (

    accuracy_score,

    balanced_accuracy_score,

    classification_report,

    confusion_matrix,

    precision_recall_fscore_support,

    )

from sklearn.model_selection import GridSearchCV, train_test_split

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.svm import SVC



# Reproducibility & plotting style

np.random.seed(42)

random.seed(42)

sns.set_theme(style="whitegrid")

plt.rcParams.update({

    "figure.figsize": (8, 5),

    "axes.titlesize": 14,

    "axes.labelsize": 12,

})



# Path configuration relative to the notebook location

ROOT_DIR = Path("..").resolve()

DATASET_DIR = ROOT_DIR / "ti3c_256"

TEST_DIR = ROOT_DIR / "test_kelas"

MODEL_DIR = ROOT_DIR / "models"

MODEL_PATH = MODEL_DIR / "pipeline_notebook.pkl"

SHAPE_PREDICTOR_PATH = ROOT_DIR / "shape_predictor_68_face_landmarks.dat"



# Shared preprocessing configuration

ROI_SIZE = (128, 128)

DWT_DECOMPOSITION_LEVEL = 2

USE_ALL_SUBBANDS = True

MAX_SAMPLES_PER_CLASS = 84  # Limit per class to keep demos fast

ENABLE_AUGMENTATION = True  # Gunakan augmentasi pencahayaan untuk training

AUGMENTATIONS_PER_SAMPLE = 2  # Jumlah variasi tambahan per citra (selain asli)

RANDOM_STATE = 42



# Ensure output directories exist

MODEL_DIR.mkdir(parents=True, exist_ok=True)



print(f"Root dir : {ROOT_DIR}")

print(f"Dataset  : {DATASET_DIR} ({'ada' if DATASET_DIR.exists() else 'tidak ada'})")

print(f"Model    : {MODEL_PATH} ({'ada' if MODEL_PATH.exists() else 'tidak ada'})")

print(f"Predictor: {SHAPE_PREDICTOR_PATH} ({'ada' if SHAPE_PREDICTOR_PATH.exists() else 'tidak ada'})")


# %% [markdown]
# # 2. Helper Utilities for Preprocessing and Metrics
# Bagian ini mendefinisikan seluruh tahapan pra-pemrosesan beserta metrik PSNR/MSE:
#
# Fungsi-fungsi ini akan dipakai ulang di setiap analisis berikutnya.

# %%
# Detector initialisation

if SHAPE_PREDICTOR_PATH.exists():

    shape_predictor = dlib.shape_predictor(str(SHAPE_PREDICTOR_PATH))

else:

    shape_predictor = None

    print("[WARN] shape_predictor_68_face_landmarks.dat tidak ditemukan. Akan memakai Haar Cascade saja.")



hog_detector = dlib.get_frontal_face_detector()

haar_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")





def retinex_single_scale(img: np.ndarray, sigma: float) -> np.ndarray:

    """Single-scale Retinex untuk normalisasi iluminasi."""

    blurred = cv2.GaussianBlur(img.astype(np.float32) + 1.0, (0, 0), sigma)

    return np.log10(img.astype(np.float32) + 1.0) - np.log10(blurred)





def multi_scale_retinex(img_gray: np.ndarray, scales=(15, 80, 250)) -> np.ndarray:

    """Multi-scale Retinex (MSR) untuk lighting yang lebih stabil."""

    retinex = np.zeros_like(img_gray, dtype=np.float32)

    for sigma in scales:

        retinex += retinex_single_scale(img_gray, sigma)

    retinex /= float(len(scales))

    retinex = (retinex - retinex.min()) / (retinex.max() - retinex.min() + 1e-6)

    return (retinex * 255).astype(np.uint8)





def advanced_lighting_normalize(img_gray: np.ndarray) -> np.ndarray:

    """MSR + CLAHE untuk menormalkan pencahayaan wajah."""

    msr = multi_scale_retinex(img_gray)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    return clahe.apply(msr)





def remove_background_grabcut(img_bgr: np.ndarray, face_rect, landmarks=None) -> np.ndarray:

    """Hilangkan latar belakang di luar wajah untuk fokus pada fitur penting."""

    h, w = img_bgr.shape[:2]

    if landmarks is not None and len(landmarks) >= 68:

        mask = np.zeros((h, w), np.uint8)

        face_contour = landmarks[0:17].copy()

        eyebrow_left = landmarks[19]

        eyebrow_right = landmarks[24]

        face_width = np.linalg.norm(landmarks[16] - landmarks[0])

        forehead_height = face_width * 0.6

        forehead_points = []

        for i in range(5):

            t = i / 4.0

            x = int(eyebrow_left[0] * (1 - t) + eyebrow_right[0] * t)

            y = int(min(eyebrow_left[1], eyebrow_right[1]) - forehead_height * np.sin(t * np.pi))

            forehead_points.append([x, y])

        face_outline = np.vstack([face_contour, np.array(forehead_points[::-1])]).astype(np.int32)

        hull = cv2.convexHull(face_outline)

        cv2.fillConvexPoly(mask, hull, 255)

        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1)

        mask = cv2.GaussianBlur(mask, (5, 5), 0)

        mask_float = mask.astype(np.float32) / 255.0

        return (img_bgr * mask_float[:, :, None]).astype(np.uint8)



    x, y, fw, fh = face_rect

    margin_x = int(fw * 0.3)

    margin_y = int(fh * 0.4)

    rect = (

        max(0, x - margin_x),

        max(0, y - margin_y),

        min(w - (x - margin_x), fw + 2 * margin_x),

        min(h - (y - margin_y), fh + 2 * margin_y),

    )

    mask = np.zeros((h, w), np.uint8)

    bgd_model = np.zeros((1, 65), np.float64)

    fgd_model = np.zeros((1, 65), np.float64)

    try:

        cv2.grabCut(img_bgr, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype(np.uint8)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        mask2 = cv2.morphologyEx(mask2, cv2.MORPH_CLOSE, kernel)

        mask2 = cv2.morphologyEx(mask2, cv2.MORPH_OPEN, kernel)

        mask2 = cv2.GaussianBlur(mask2.astype(np.float32), (5, 5), 0)

        return (img_bgr * mask2[:, :, None]).astype(np.uint8)

    except Exception:

        return img_bgr





def detect_face_multi_scale(img_bgr: np.ndarray):

    """Gabungkan deteksi HOG dlib dan Haar cascade."""

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    dets = hog_detector(gray, 1)

    if len(dets) > 0:

        rect = dets[0]

        return (rect.left(), rect.top(), rect.width(), rect.height()), 1.0

    faces = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))

    if len(faces) == 0:

        raise ValueError("Tidak ada wajah terdeteksi")

    face_rect = max(faces, key=lambda r: r[2] * r[3])

    return face_rect, 0.8





def get_facial_landmarks(img_gray: np.ndarray, face_rect):

    """Ambil 68 landmark wajah jika shape predictor tersedia."""

    if shape_predictor is None:

        return None

    x, y, w, h = face_rect

    rect = dlib.rectangle(int(x), int(y), int(x + w), int(y + h))

    try:

        shape = shape_predictor(img_gray, rect)

        return np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)])

    except Exception:

        return None





def align_face(img_bgr: np.ndarray, landmarks):

    """Rotasi wajah agar kedua mata sejajar."""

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





def crop_lower_face_enhanced(img_bgr: np.ndarray, landmarks, include_eyes=False) -> np.ndarray:

    """Potong ROI wajah (bisa termasuk mata) dengan padding aman."""

    if landmarks is None or len(landmarks) < 68:

        h, w = img_bgr.shape[:2]

        top = int(h * 0.2) if include_eyes else int(h * 0.4)

        roi = img_bgr[top:, :]

        return cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), ROI_SIZE, interpolation=cv2.INTER_AREA)

    jaw_points = landmarks[0:17]

    left_x = int(np.min(jaw_points[:, 0]))

    right_x = int(np.max(jaw_points[:, 0]))

    if include_eyes:

        top_y = int(np.min(landmarks[17:27, 1]))

    else:

        top_y = int(landmarks[29][1])

    bottom_y = int(landmarks[8][1])

    width = right_x - left_x

    height = bottom_y - top_y

    padding_x = int(width * 0.01)

    padding_y = int(height * 0.05)

    h_img, w_img = img_bgr.shape[:2]

    left = max(0, left_x - padding_x)

    right = min(w_img, right_x + padding_x)

    top = max(0, top_y - padding_y)

    bottom = min(h_img, bottom_y + padding_y)

    if left >= right or top >= bottom:

        h, w = img_bgr.shape[:2]

        top = int(h * 0.2) if include_eyes else int(h * 0.4)

        roi = img_bgr[top:, :]

        return cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), ROI_SIZE, interpolation=cv2.INTER_AREA)

    roi = img_bgr[top:bottom, left:right]

    if roi.size == 0:

        h, w = img_bgr.shape[:2]

        top = int(h * 0.2) if include_eyes else int(h * 0.4)

        roi = img_bgr[top:, :]

    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi

    return cv2.resize(roi_gray, ROI_SIZE, interpolation=cv2.INTER_AREA)





def generate_lighting_augmentations(roi_gray: np.ndarray, num_augments=3):

    """Variasi pencahayaan sederhana untuk augmentasi."""

    augmented = [roi_gray]

    for factor in [0.3, 1.1]:

        adjusted = np.clip(roi_gray.astype(np.float32) * factor, 0, 255).astype(np.uint8)

        augmented.append(adjusted)

        if len(augmented) >= num_augments + 1:

            break

    if len(augmented) < num_augments + 1:

        for gamma in [0.8, 1.2]:

            table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)

            augmented.append(cv2.LUT(roi_gray, table))

            if len(augmented) >= num_augments + 1:

                break

    return augmented[: num_augments + 1]





def extract_dwt_features(roi_gray: np.ndarray, dwt_level=DWT_DECOMPOSITION_LEVEL, wavelet="haar", use_all_subbands=USE_ALL_SUBBANDS) -> np.ndarray:
    """Ekstraksi fitur DWT (semua subband dari semua level)."""
    arr = roi_gray.astype(np.float32) / 255.0
    coeffs = pywt.wavedec2(arr, wavelet=wavelet, level=dwt_level)
    all_coeffs = []
    for coeff in coeffs:
        if isinstance(coeff, tuple):
            all_coeffs.extend(coeff)
        else:
            all_coeffs.append(coeff)
    return np.concatenate([c.flatten() for c in all_coeffs])





def compute_mse(reference: np.ndarray, processed: np.ndarray) -> float:

    """Hitung Mean Squared Error sesuai rumus MSE."""

    diff = reference.astype(np.float32) - processed.astype(np.float32)

    return float(np.mean(diff ** 2))





def compute_psnr(reference: np.ndarray, processed: np.ndarray, max_value: float = 255.0) -> float:

    """Hitung PSNR berbasis MSE; nilai tak hingga bila MSE nol."""

    mse = compute_mse(reference, processed)

    if mse == 0:

        return float("inf")

    return 10.0 * np.log10((max_value ** 2) / mse)





def detailed_preprocess(image_path: Path, include_eyes: bool = False):

    """Pipeline lengkap untuk satu gambar, mengembalikan seluruh artefak perantara."""

    image_path = Path(image_path)

    original_bgr = cv2.imread(str(image_path))

    if original_bgr is None:

        raise FileNotFoundError(f"Gagal membaca gambar: {image_path}")

    face_rect, _ = detect_face_multi_scale(original_bgr)

    gray_initial = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)

    landmarks = get_facial_landmarks(gray_initial, face_rect)

    bg_removed = remove_background_grabcut(original_bgr, face_rect, landmarks)

    gray_bg_removed = cv2.cvtColor(bg_removed, cv2.COLOR_BGR2GRAY)

    gray_normalized = advanced_lighting_normalize(gray_bg_removed)

    img_processed = cv2.cvtColor(gray_normalized, cv2.COLOR_GRAY2BGR)

    aligned, angle = align_face(img_processed, landmarks)

    aligned_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)

    if landmarks is not None and angle != 0:

        h, w = img_processed.shape[:2]

        center = (w // 2, h // 2)

        M = cv2.getRotationMatrix2D(center, angle, 1.0)

        landmarks_homog = np.hstack([landmarks, np.ones((landmarks.shape[0], 1))])

        landmarks = (M @ landmarks_homog.T).T

    roi = crop_lower_face_enhanced(aligned, landmarks, include_eyes=include_eyes)

    coeffs = pywt.wavedec2(roi.astype(np.float32) / 255.0, wavelet="haar", level=DWT_DECOMPOSITION_LEVEL)

    subbands = {}

    for i in range(len(coeffs)):

        if i == 0:

            level = DWT_DECOMPOSITION_LEVEL

            subbands[f"LL{level}"] = coeffs[0]

        else:

            level = DWT_DECOMPOSITION_LEVEL - i + 1

            lh, hl, hh = coeffs[i]

            subbands[f"LH{level}"] = lh

            subbands[f"HL{level}"] = hl

            subbands[f"HH{level}"] = hh

    features = extract_dwt_features(roi)

    mse = compute_mse(gray_bg_removed, gray_normalized)

    psnr = compute_psnr(gray_bg_removed, gray_normalized)

    return {

        "image_path": image_path,

        "original_bgr": original_bgr,

        "bg_removed_bgr": bg_removed,

        "gray_pre": gray_bg_removed,

        "gray_post": gray_normalized,

        "aligned_bgr": aligned,

        "aligned_gray": aligned_gray,

    "roi": roi,

    "subbands": subbands,

    "features": features,
        "mse": mse,

        "psnr": psnr,

        "face_rect": face_rect,

        "landmarks": landmarks,

    }





def load_pipeline_artifact(path: Path = MODEL_PATH):

    """Muat pipeline PCA+SVM yang sudah dilatih."""

    if not path.exists():

        raise FileNotFoundError(f"Model tidak ditemukan: {path}")

    payload = joblib.load(path)

    if isinstance(payload, dict) and "pipeline" in payload:

        pipeline = payload["pipeline"]

        metadata = payload.get("metadata", {})

    else:

        pipeline = payload

        metadata = {}

    return pipeline, metadata



# %% [markdown]
# # 3. Dataset Loading and Inspection
# Mari kita eksplor struktur dataset wajah (sub-folder per identitas), menghitung jumlah citra, dan menyiapkan tabel ringkas yang akan dipakai di langkah berikutnya.

# %%
# Kumpulkan informasi dataset
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_dataset_info(base_dir: Path):
    records = []
    class_to_paths = {}
    if not base_dir.exists():
        return pd.DataFrame(), class_to_paths
    for label_dir in sorted(base_dir.iterdir()):
        if not label_dir.is_dir():
            continue
        image_paths = sorted(
            [p for p in label_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        )
        if not image_paths:
            continue
        class_to_paths[label_dir.name] = image_paths
        records.append(
            {
                "label": label_dir.name,
                "num_images": len(image_paths),
                "sample_image": str(image_paths[0].relative_to(ROOT_DIR)),
            }
        )
    df = pd.DataFrame(records).sort_values("label").reset_index(drop=True)
    return df, class_to_paths

train_df, train_paths = collect_dataset_info(DATASET_DIR)
test_df, test_paths = collect_dataset_info(TEST_DIR)

print(f"Jumlah kelas train : {len(train_paths)}")
print(f"Jumlah kelas test  : {len(test_paths)}")
print(f"Total citra train  : {train_df['num_images'].sum() if not train_df.empty else 0}")
print(f"Total citra test   : {test_df['num_images'].sum() if not test_df.empty else 0}")

if not train_df.empty:
    display(train_df)
else:
    print("[WARN] Folder train belum tersedia/berisi.")

if not test_df.empty:
    display(test_df)


# %% [markdown]
# # 4. Single Image Workflow Visualization (Original → Preprocess → Feature Map → Prediction)
# Kita pilih satu contoh wajah, jalankan seluruh pipeline, lalu tampilkan rangkaian visual:
# 1. Citra asli
# 2. ROI hasil pra-pemrosesan
# 3. Peta fitur (LL band DWT)
# 4. Visualisasi hasil klasifikasi dan probabilitas

# %%
# Pilih satu sampel dan visualisasikan seluruh pipeline

try:

    pipeline, pipeline_metadata = load_pipeline_artifact(MODEL_PATH)

    print(f"Model termuat dari {MODEL_PATH.name} (fit {pipeline_metadata.get('created_at', 'N/A')}).")

except FileNotFoundError as err:

    pipeline = None

    pipeline_metadata = {}

    print(f"[WARN] {err}. Beberapa sel evaluasi akan dilewati sampai model dilatih ulang.")



single_sample_artifacts = None

single_sample_probs = None

single_sample_prediction = None



if pipeline is not None and train_paths:

    sample_label = sorted(train_paths.keys())[0]

    sample_image = train_paths[sample_label][0]

    print(f"Contoh yang dipakai: {sample_label} → {sample_image.name}")

    artifacts = detailed_preprocess(sample_image)



    features_scaled = pipeline.named_steps["scaler"].transform([artifacts["features"]])

    features_pca = pipeline.named_steps["pca"].transform(features_scaled)

    probs = pipeline.named_steps["svc"].predict_proba(features_pca)[0]

    classes = pipeline.named_steps["svc"].classes_

    pred_idx = int(np.argmax(probs))

    pred_label = classes[pred_idx]



    # Visualisasi penuh tiap tahap ekstraksi

    fig1, axes1 = plt.subplots(2, 3, figsize=(18, 10))

    axes1[0, 0].imshow(cv2.cvtColor(artifacts["original_bgr"], cv2.COLOR_BGR2RGB))

    axes1[0, 0].set_title("Original BGR")

    axes1[0, 0].axis("off")



    axes1[0, 1].imshow(cv2.cvtColor(artifacts["bg_removed_bgr"], cv2.COLOR_BGR2RGB))

    axes1[0, 1].set_title("Background Removed")

    axes1[0, 1].axis("off")



    axes1[0, 2].imshow(artifacts["gray_pre"], cmap="gray")

    axes1[0, 2].set_title("Gray Before Normalise")

    axes1[0, 2].axis("off")



    axes1[1, 0].imshow(artifacts["gray_post"], cmap="gray")

    axes1[1, 0].set_title("Gray After MSR+CLAHE")

    axes1[1, 0].axis("off")



    axes1[1, 1].imshow(artifacts["aligned_gray"], cmap="gray")

    axes1[1, 1].set_title("Aligned Face")

    axes1[1, 1].axis("off")



    axes1[1, 2].imshow(artifacts["roi"], cmap="gray")

    axes1[1, 2].set_title("ROI (Input DWT)")

    axes1[1, 2].axis("off")

    plt.tight_layout()

    plt.show()



    # Visualisasi semua subband DWT dari semua level

    num_subbands = len(artifacts["subbands"])

    cols = 4

    rows = (num_subbands + cols - 1) // cols

    fig2, axes2 = plt.subplots(rows, cols, figsize=(16, 4 * rows))

    axes2 = axes2.flatten()

    for ax, (band_name, band_matrix) in zip(axes2, artifacts["subbands"].items()):

        ax.imshow(band_matrix, cmap="magma")

        ax.set_title(f"{band_name} band")

        ax.axis("off")

    # Hide unused axes

    for ax in axes2[len(artifacts["subbands"]):]:

        ax.axis("off")

    plt.tight_layout()

    plt.show()



    # Print matrix details for each subband

    print("\nSubband Matrix Details:")

    for band_name, band_matrix in artifacts["subbands"].items():

        print(f"\n{band_name} band:")

        print(f"  Shape: {band_matrix.shape}")

        print(f"  Array (first 5x5):\n{band_matrix[:5, :5]}")

        print(f"  Min: {band_matrix.min():.4f}, Max: {band_matrix.max():.4f}, Mean: {band_matrix.mean():.4f}")



    # Calculate and print proportions

    total_elements = sum(band_matrix.size for band_matrix in artifacts["subbands"].values())

    total_variance = sum(np.var(band_matrix.flatten()) for band_matrix in artifacts["subbands"].values())

    print(f"\nTotal feature elements: {total_elements}")

    print(f"Total variance: {total_variance:.4f}")

    print("\nSubband Proportions:")

    for band_name, band_matrix in artifacts["subbands"].items():

        size_prop = band_matrix.size / total_elements

        var = np.var(band_matrix.flatten())

        var_prop = var / total_variance

        print(f"  {band_name}: Size proportion: {size_prop:.4f}, Variance proportion: {var_prop:.4f}")



    # Print PCA details if pipeline is loaded

    if pipeline is not None:

        pca = pipeline.named_steps["pca"]

        print("\nPCA Details:")

        print(f"  Number of components: {pca.n_components_}")

        print(f"  Explained variance: {pca.explained_variance_[:10]}")  # First 10

        print(f"  Explained variance ratio: {pca.explained_variance_ratio_[:10]}")  # First 10

        print(f"  Total explained variance: {pca.explained_variance_ratio_.sum():.4f}")

        print(f"  Components shape: {pca.components_.shape}")

        print(f"  First component (first 10 weights): {pca.components_[0][:10]}")  # First 10 weights of first component



        # Visualization of explained variance

        explained_ratios = pca.explained_variance_ratio_

        cumulative = np.cumsum(explained_ratios)

        plt.figure(figsize=(12, 4))

        plt.subplot(1, 3, 1)

        plt.plot(explained_ratios[:20], marker='o', linestyle='-')

        plt.title('Explained Variance Ratio per Component')

        plt.xlabel('Component Index')

        plt.ylabel('Explained Variance Ratio')

        plt.grid(True)

        plt.subplot(1, 3, 2)

        plt.plot(cumulative[:20], marker='o', linestyle='-')

        plt.title('Cumulative Explained Variance Ratio')

        plt.xlabel('Component Index')

        plt.ylabel('Cumulative Ratio')

        plt.grid(True)

        plt.subplot(1, 3, 3)

        plt.bar(range(len(explained_ratios[:10])), explained_ratios[:10])

        plt.title('Top 10 Explained Variance Ratios')

        plt.xlabel('Component Index')

        plt.ylabel('Ratio')

        plt.xticks(range(10))

        plt.tight_layout()

        plt.show()



        # Print cumulative explained variance in percentage

        print("\nCumulative Explained Variance (%):")

        for i in range(1, min(11, len(cumulative) + 1)):

            print(f"  First {i} components: {cumulative[i-1] * 100:.3f}%")



    # Visualisasi prediksi akhir

    fig3, ax3 = plt.subplots(1, 1, figsize=(4, 4))

    ax3.imshow(artifacts["roi"], cmap="gray")

    ax3.set_title(f"Prediksi: {pred_label}\nProb: {probs[pred_idx]:.1%}")

    ax3.axis("off")

    plt.tight_layout()

    plt.show()



    prob_df = pd.DataFrame({"class": classes, "probability": probs}).sort_values("probability", ascending=False)

    display(prob_df.head())

    print(f"MSE pre/post : {artifacts['mse']:.4f}")

    print(f"PSNR pre/post: {artifacts['psnr']:.2f} dB")



    single_sample_artifacts = artifacts

    single_sample_probs = probs

    single_sample_prediction = pred_label

else:

    print("[INFO] Lewati visualisasi karena model atau dataset belum tersedia.")


# %% [markdown]
# # 5. Batch Feature Extraction via DWT
# Selanjutnya kita proses sekumpulan citra (maksimal `MAX_SAMPLES_PER_CLASS` per kelas) untuk mengekstrak fitur DWT.
# Dataset hasil ekstraksi akan dipakai ulang untuk pelatihan dan evaluasi.

# %%
# Ekstraksi fitur batch + statistik pra-pemrosesan

extraction_records = []

detection_failures = []

total_samples = 0

total_augmented = 0



for label, paths in train_paths.items():

    subset = paths[:MAX_SAMPLES_PER_CLASS]

    for img_path in subset:

        total_samples += 1

        try:

            artifacts = detailed_preprocess(img_path)

            extraction_records.append(

                {

                    "label": label,

                    "image_path": img_path,

                    "features": artifacts["features"],

                    "mse": artifacts["mse"],

                    "psnr": artifacts["psnr"],

                    "augmentation": "orig",

                }

            )

            if ENABLE_AUGMENTATION:

                augmented_rois = generate_lighting_augmentations(

                    artifacts["roi"], num_augments=AUGMENTATIONS_PER_SAMPLE

                )

                for aug_idx, aug_roi in enumerate(augmented_rois[1:], start=1):

                    aug_features = extract_dwt_features(aug_roi)

                    extraction_records.append(

                        {

                            "label": label,

                            "image_path": img_path,

                            "features": aug_features,

                            "mse": np.nan,

                            "psnr": np.nan,

                            "augmentation": f"lighting_{aug_idx}",

                        }

                    )

                    total_augmented += 1

        except Exception as err:

            detection_failures.append({"label": label, "image_path": img_path, "error": str(err)})



print(f"Total sampel dianalisis : {total_samples}")

print(f"Berhasil diproses      : {len(extraction_records) - total_augmented}")

print(f"Total augmentasi       : {total_augmented}")

print(f"Gagal deteksi wajah    : {len(detection_failures)}")



if detection_failures:

    display(pd.DataFrame(detection_failures).head())



if extraction_records:

    features_array = np.stack([rec["features"] for rec in extraction_records])

    labels_array = np.array([rec["label"] for rec in extraction_records], dtype=object)

    metrics_base = [rec for rec in extraction_records if rec.get("augmentation", "orig") == "orig"]

    if metrics_base:

        metrics_df = pd.DataFrame(

            {

                "label": [rec["label"] for rec in metrics_base],

                "mse": [rec["mse"] for rec in metrics_base],

                "psnr": [rec["psnr"] for rec in metrics_base],

            }

        )

        display(metrics_df.groupby("label").agg(["mean", "std", "count"]).round(3))

    else:

        metrics_df = pd.DataFrame()

else:

    features_array = np.empty((0, ROI_SIZE[0]))

    labels_array = np.array([], dtype=object)

    metrics_df = pd.DataFrame()


# %% [markdown]
# # 6. Model Training with PCA-SVM Pipeline
# Jika diinginkan, kita bisa melatih ulang pipeline StandardScaler → PCA → SVC menggunakan fitur DWT yang baru saja diekstraksi.
# Set `RETRAIN_MODEL = True` bila ingin menimpa model lama atau saat file `.pkl` belum tersedia.

# %%
# Opsi pelatihan ulang pipeline PCA+SVM
RETRAIN_MODEL = True  # Ubah menjadi True bila ingin melatih ulang dan menyimpan model

train_test_data = {}
training_results_df = pd.DataFrame()
extraction_df = pd.DataFrame(extraction_records)

if features_array.size == 0:
    print("[WARN] Belum ada fitur yang diekstraksi. Jalankan Section 5 terlebih dahulu.")
else:
    indices = np.arange(features_array.shape[0])
    idx_train, idx_test = train_test_split(
        indices,
        test_size=0.2,
        stratify=labels_array,
        random_state=RANDOM_STATE,
    )
    X_train, X_test = features_array[idx_train], features_array[idx_test]
    y_train, y_test = labels_array[idx_train], labels_array[idx_test]
    train_split_df = extraction_df.iloc[idx_train].reset_index(drop=True)
    test_split_df = extraction_df.iloc[idx_test].reset_index(drop=True)

    train_test_data = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_df": train_split_df,
        "test_df": test_split_df,
    }

    if RETRAIN_MODEL:
        c_values = [0.3, 0.5, 1.0, 3.0]
        base_pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=0.95, whiten=False, random_state=RANDOM_STATE)),
                (
                    "svc",
                    SVC(
                        C=1.0,
                        kernel="rbf",
                        gamma="scale",
                        probability=True,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        param_grid = {"svc__C": c_values}
        grid = GridSearchCV(
            estimator=base_pipeline,
            param_grid=param_grid,
            scoring="accuracy",
            cv=3,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        cv_results = pd.DataFrame(grid.cv_results_)
        training_results_df = (
            cv_results[["param_svc__C", "mean_test_score", "std_test_score"]]
            .rename(
                columns={
                    "param_svc__C": "C",
                    "mean_test_score": "cv_mean_accuracy",
                    "std_test_score": "cv_std_accuracy",
                }
            )
            .sort_values("cv_mean_accuracy", ascending=False)
            .reset_index(drop=True)
        )
        display(training_results_df)

        best_model = grid.best_estimator_
        best_c = grid.best_params_["svc__C"]
        y_pred = best_model.predict(X_test)
        holdout_acc = accuracy_score(y_test, y_pred)

        metadata = {
            "created_at": pd.Timestamp.utcnow().isoformat(),
            "dwt_level": DWT_DECOMPOSITION_LEVEL,
            "roi_size": ROI_SIZE,
            "n_samples": int(len(labels_array)),
            "n_classes": int(len(np.unique(labels_array))),
            "best_c": best_c,
            "holdout_acc": float(holdout_acc),
        }
        joblib.dump({"pipeline": best_model, "metadata": metadata}, MODEL_PATH, compress=3)
        print(f"Model baru disimpan ke {MODEL_PATH}")
        pipeline = best_model
        pipeline_metadata = metadata
    else:
        print("[INFO] Menggunakan model yang sudah ada di disk. Set RETRAIN_MODEL=True untuk melatih ulang.")

# %% [markdown]
# # 7. Evaluation Metrics and Confusion Matrix
# Gunakan set uji hasil split untuk menghitung metrik klasifikasi (accuracy, balanced accuracy, precision, recall)
# serta menampilkan confusion matrix dalam bentuk heatmap.

# %%
# Evaluasi komprehensif pada set uji
from sklearn.metrics import classification_report

evaluation_results = {}

if pipeline is None:
    print("[WARN] Pipeline belum termuat. Jalankan Section 6 dengan RETRAIN_MODEL=True atau pastikan file model tersedia.")
elif not train_test_data:
    print("[WARN] Data train/test belum disiapkan. Jalankan Section 5 terlebih dahulu.")
else:
    X_test = train_test_data["X_test"]
    y_test = train_test_data["y_test"]

    scaler = pipeline.named_steps["scaler"]
    pca = pipeline.named_steps["pca"]
    svc = pipeline.named_steps["svc"]

    X_test_scaled = scaler.transform(X_test)
    X_test_pca = pca.transform(X_test_scaled)
    y_pred = svc.predict(X_test_pca)
    y_prob = svc.predict_proba(X_test_pca)

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report_dict).transpose().round(3)
    cm = confusion_matrix(y_test, y_pred, labels=svc.classes_)

    print(f"Accuracy          : {acc:.3f}")
    print(f"Balanced Accuracy : {bal_acc:.3f}")
    display(report_df)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=svc.classes_, yticklabels=svc.classes_)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    evaluation_results = {
        "y_test": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "classes": svc.classes_,
        "acc": acc,
        "balanced_acc": bal_acc,
        "report_df": report_df,
        "confusion_matrix": cm,
    }

# %% [markdown]
# # 8. Quantitative Analysis: Accuracy, PSNR, MSE
# Di sini kita gabungkan statistik deteksi dan klasifikasi:
# - Akurasi deteksi wajah (jumlah sukses vs total)
# - Akurasi klasifikasi
# - Rata-rata PSNR dan MSE sebelum–sesudah pra-pemrosesan, baik global maupun per kelas

# %%
# Ringkasan kuantitatif deteksi & klasifikasi

quantitative_summary = {}



detection_total = total_samples if 'total_samples' in globals() else 0

base_records = [rec for rec in extraction_records if rec.get("augmentation", "orig") == "orig"]

detection_success = len(base_records)

detection_accuracy = (detection_success / detection_total) if detection_total else 0.0



classification_accuracy = evaluation_results.get("acc", np.nan)

classification_bal_acc = evaluation_results.get("balanced_acc", np.nan)



mean_mse = metrics_df["mse"].mean() if not metrics_df.empty else np.nan

mean_psnr = metrics_df["psnr"].mean() if not metrics_df.empty else np.nan



summary_table = pd.DataFrame(

    [

        {"Metric": "Detection Accuracy", "Value": detection_accuracy},

        {"Metric": "Classification Accuracy", "Value": classification_accuracy},

        {"Metric": "Balanced Accuracy", "Value": classification_bal_acc},

        {"Metric": "Mean MSE (pre vs post)", "Value": mean_mse},

        {"Metric": "Mean PSNR (pre vs post)", "Value": mean_psnr},

    ]

).round(4)



display(summary_table)



# Akurasi deteksi per kelas

success_counts = Counter([rec["label"] for rec in base_records])

fail_counts = Counter([fail["label"] for fail in detection_failures])



per_class_detection = []

for label in sorted(set(list(success_counts.keys()) + list(fail_counts.keys()))):

    total = success_counts[label] + fail_counts[label]

    acc = success_counts[label] / total if total else np.nan

    per_class_detection.append({"label": label, "det_accuracy": acc, "total_images": total})

per_class_detection_df = pd.DataFrame(per_class_detection).sort_values("label")

if not per_class_detection_df.empty:

    display(per_class_detection_df)



# PSNR/MSE agregat per kelas

if not metrics_df.empty:

    per_class_quality = metrics_df.groupby("label").agg({"mse": "mean", "psnr": "mean"}).round(4)

    display(per_class_quality)

else:

    per_class_quality = pd.DataFrame()



quantitative_summary = {

    "summary_table": summary_table,

    "per_class_detection": per_class_detection_df,

    "per_class_quality": per_class_quality,

}


# %% [markdown]
# # 9. Result Visualization: Histograms, Graphs, Tables
# Bagian ini memenuhi syarat visualisasi tambahan: histogram probabilitas, tabel akurasi, grafik per kelas,
# serta kurva pembelajaran sederhana.

# %%
# Visualisasi tambahan: histogram, tabel, dan grafik ringkas
if evaluation_results:
    classes = evaluation_results["classes"]
    cm = evaluation_results["confusion_matrix"]
    max_probs = evaluation_results["y_prob"].max(axis=1)

    plt.figure(figsize=(6, 4))
    plt.hist(max_probs, bins=10, range=(0, 1), color="#4c72b0", edgecolor="black")
    plt.title("Histogram Probabilitas Prediksi (max)")
    plt.xlabel("Probabilitas")
    plt.ylabel("Jumlah Sampel")
    plt.tight_layout()
    plt.show()

    class_acc_records = []
    for idx, cls in enumerate(classes):
        total = cm[idx].sum()
        acc = cm[idx, idx] / total if total else np.nan
        class_acc_records.append({"label": cls, "accuracy": acc, "support": int(total)})
    class_acc_df = pd.DataFrame(class_acc_records).sort_values("label")
    display(class_acc_df.round(3))

    plt.figure(figsize=(7, 4))
    sns.barplot(data=class_acc_df, x="label", y="accuracy", palette="crest")
    plt.ylim(0, 1)
    plt.title("Akurasi per Kelas")
    plt.xlabel("Label")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.show()
else:
    print("[INFO] Histogram probabilitas dilewati karena hasil evaluasi belum tersedia.")

if single_sample_artifacts is not None:
    plt.figure(figsize=(6, 4))
    plt.hist(single_sample_artifacts["roi"].ravel(), bins=30, color="#dd8452", edgecolor="black")
    plt.title("Histogram Intensitas ROI (contoh tunggal)")
    plt.xlabel("Nilai Piksel")
    plt.ylabel("Frekuensi")
    plt.tight_layout()
    plt.show()

if quantitative_summary:
    display(quantitative_summary.get("summary_table"))

if not per_class_detection_df.empty:
    plt.figure(figsize=(7, 4))
    sns.barplot(data=per_class_detection_df, x="label", y="det_accuracy", palette="flare")
    plt.ylim(0, 1)
    plt.title("Akurasi Deteksi per Kelas")
    plt.xlabel("Label")
    plt.ylabel("Detection Accuracy")
    plt.tight_layout()
    plt.show()

if isinstance(per_class_quality, pd.DataFrame) and not per_class_quality.empty:
    fig, ax1 = plt.subplots(figsize=(7, 4))
    per_class_quality["psnr"].plot(kind="bar", ax=ax1, color="#55a868")
    ax1.set_ylabel("PSNR (dB)")
    ax1.set_title("PSNR per Kelas")
    plt.tight_layout()
    plt.show()

    fig, ax2 = plt.subplots(figsize=(7, 4))
    per_class_quality["mse"].plot(kind="bar", ax=ax2, color="#c44e52")
    ax2.set_ylabel("MSE")
    ax2.set_title("MSE per Kelas")
    plt.tight_layout()
    plt.show()


# %% [markdown]
# # 10. Interactive Inference & Reporting
# Tambahkan sel interaktif untuk melakukan inferensi ad-hoc serta ekspor laporan ringkas.
# Ubah path gambar pada variabel `custom_image_path` untuk mencoba citra baru.

# %%
# Fungsi inferensi interaktif dan ekspor laporan
from IPython.display import display

def predict_custom_image(image_path: Path, include_eyes: bool = False):
    if pipeline is None:
        raise RuntimeError("Pipeline belum termuat. Pastikan Section 6 berhasil dijalankan atau model tersedia.")
    artifacts = detailed_preprocess(image_path, include_eyes=include_eyes)
    features_scaled = pipeline.named_steps["scaler"].transform([artifacts["features"]])
    features_pca = pipeline.named_steps["pca"].transform(features_scaled)
    probs = pipeline.named_steps["svc"].predict_proba(features_pca)[0]
    classes = pipeline.named_steps["svc"].classes_
    pred_idx = int(np.argmax(probs))
    pred_label = classes[pred_idx]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(cv2.cvtColor(artifacts["original_bgr"], cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original")
    axes[0].axis("off")

    sns.barplot(x=probs, y=classes, orient="h", ax=axes[1], palette="Blues_r")
    axes[1].set_title("Probabilitas Kelas")
    axes[1].set_xlim(0, 1)
    plt.tight_layout()
    plt.show()

    prob_df = pd.DataFrame({"class": classes, "probability": probs}).sort_values("probability", ascending=False)
    display(prob_df)
    print(f"Prediksi: {pred_label} (prob {probs[pred_idx]:.2%})")
    print(f"PSNR sampel ini: {artifacts['psnr']:.2f} dB | MSE: {artifacts['mse']:.4f}")
    return {"prediction": pred_label, "probs": prob_df, "artifacts": artifacts}


# Ganti path di bawah dengan citra uji lain sesuai kebutuhan
custom_image_path = Path(f"{TEST_DIR}/Rifqi/20251208_082115.jpg") if single_sample_artifacts else None
if custom_image_path and custom_image_path.exists():
    _ = predict_custom_image(custom_image_path)
else:
    print("[INFO] Atur variabel custom_image_path ke file wajah yang ingin diuji.")

# Contoh ekspor ringkas (tidak otomatis menimpa file)
if evaluation_results:
    export_df = evaluation_results["report_df"].copy()
    export_path = ROOT_DIR / "notebooks" / "classification_report.csv"
    export_df.to_csv(export_path, index=True)
    print(f"Laporan klasifikasi disimpan ke {export_path}")
