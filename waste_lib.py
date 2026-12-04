"""
waste_lib.py  —  Waste Segmentation & Classification (DIP Lab + small ML Lab model).

Major focus: DIP Lab 01-10 image processing & segmentation pipeline:
  01_negative_transformation.py  : 255 - img
  02_log_transformation.py       : c * np.log(1 + img)
  03_gamma_transformation.py     : 255 * (img / 255.0) ** gamma
  04_zooming.py                  : cv2.resize(...)
  05_histogram_equalization.py   : cv2.equalizeHist(img)
  06_spatial_filtering.py        : cv2.GaussianBlur(img, (5, 5), 0)
  07_edge_detection.py           : cv2.Canny(img, 100, 200)
  08_image_segmentation.py       : cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
  09_morphological_operations.py : cv2.erode / cv2.dilate with 5x5 ones kernel
  10_color_image_processing.py   : cv2.split(img) -> b, g, r

ML Lab (small stored model):
  exp4.py           : DecisionTreeClassifier(criterion="entropy"), LabelEncoder
  exp7.py           : train_test_split, accuracy_score
  face_detection.py : cv2.cvtColor, cv2.VideoCapture, matplotlib.pyplot
"""

import os
import pickle
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier


# =====================================================================
#  CONFIG
# =====================================================================
IMAGE_PATH = "data/samples/plastic_bottle.jpg"
FEATURES_CSV = "data/processed/features.csv"
MODEL_PATH = "models/waste_model.pkl"
CLASSES = ["plastic", "paper", "metal"]

FEATURE_NAMES = [
    # Mask & Edge features (from DIP 07, 08, 09)
    "area_pixels", "area_ratio", "edge_pixels", "edge_density",
    # Color channel features (from DIP 10: cv2.split)
    "mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b", "color_intensity",
    # Intensity & Enhancement features (from DIP 01, 02, 03, 05)
    "gray_mean", "gray_std", "eq_mean", "log_mean", "gamma_mean", "neg_mean",
]


# =====================================================================
#  DIP LAB PRACTICALS 1-10 (exact operations from DIP Lab folder)
# =====================================================================
def dip_negative(img_gray):
    """DIP Lab 01: Negative transformation (255 - img)."""
    return 255 - img_gray


def dip_log(img_gray):
    """DIP Lab 02: Log transformation."""
    c = 255.0 / np.log(256.0)
    log_img = c * np.log(1.0 + img_gray.astype(np.float32))
    return np.uint8(log_img)


def dip_gamma(img_gray, gamma=0.5):
    """DIP Lab 03: Gamma transformation."""
    result = 255.0 * (img_gray / 255.0) ** gamma
    return np.uint8(result)


def dip_zoom(img, fx=2, fy=2):
    """DIP Lab 04: Zooming / resizing."""
    return cv2.resize(img, None, fx=fx, fy=fy)


def dip_histogram_equalize(img_gray):
    """DIP Lab 05: Histogram equalization."""
    return cv2.equalizeHist(img_gray)


def dip_spatial_filter(img, ksize=5):
    """DIP Lab 06: Spatial filtering (Gaussian blur)."""
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def dip_canny_edges(img_gray, t1=100, t2=200):
    """DIP Lab 07: Edge detection (Canny)."""
    return cv2.Canny(img_gray, t1, t2)


def dip_threshold_segment(img_gray, thresh=127):
    """DIP Lab 08: Image segmentation (binary threshold)."""
    _, segmented = cv2.threshold(img_gray, thresh, 255, cv2.THRESH_BINARY)
    return segmented


def dip_morphology(img_gray, ksize=5):
    """DIP Lab 09: Morphological operations (erosion + dilation)."""
    kernel = np.ones((ksize, ksize), np.uint8)
    erosion = cv2.erode(img_gray, kernel)
    dilation = cv2.dilate(img_gray, kernel)
    return erosion, dilation


def dip_bgr_channels(img_color):
    """DIP Lab 10: Color image processing (split BGR channels)."""
    return cv2.split(img_color)


# =====================================================================
#  SEGMENTATION PIPELINE (DIP Lab 01-10)
# =====================================================================
def preprocess_and_segment(image_path, size=(400, 300)):
    """
    Run the DIP Lab 01-10 pipeline on an image and return a dict with all
    intermediate DIP outputs and the final cleaned binary mask.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    # DIP 04: Resize to standard dimensions
    resized = cv2.resize(img, size)

    # ML Lab (face_detection.py): Convert BGR to Grayscale
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # DIP 06: Spatial filtering (Gaussian blur) to remove noise
    blurred = dip_spatial_filter(gray, ksize=5)

    # DIP 05, 03, 02, 01: Intensity & contrast transformations
    equalized = dip_histogram_equalize(blurred)
    gamma_img = dip_gamma(blurred, gamma=0.5)
    log_img = dip_log(blurred)
    neg_img = dip_negative(blurred)

    # DIP 07: Canny edge detection on equalized image
    edges = dip_canny_edges(equalized, 100, 200)

    # DIP 08: Binary threshold segmentation
    segmented = dip_threshold_segment(blurred, thresh=127)

    # Invert bright-background mask using DIP 01 so object is white (255)
    if np.mean(segmented) > 127:
        segmented = dip_negative(segmented)

    # DIP 09: Morphological erosion followed by dilation to clean noise
    erosion, _ = dip_morphology(segmented, ksize=5)
    _, mask = dip_morphology(erosion, ksize=5)

    # DIP 10: Split BGR color channels
    b, g, r = dip_bgr_channels(resized)

    return {
        "color": resized,
        "gray": gray,
        "blurred": blurred,
        "equalized": equalized,
        "gamma": gamma_img,
        "log": log_img,
        "negative": neg_img,
        "edges": edges,
        "segmented_raw": segmented,
        "mask": mask,
        "b": b,
        "g": g,
        "r": r,
    }


def show_dip_pipeline(image_path, save_path=None):
    """Visualize the DIP Lab 01-10 steps using matplotlib."""
    data = preprocess_and_segment(image_path)
    if data is None:
        print("Cannot load image:", image_path)
        return

    panels = [
        ("Original (DIP 04)", cv2.cvtColor(data["color"], cv2.COLOR_BGR2RGB), None),
        ("Negative (DIP 01)", data["negative"], "gray"),
        ("Log (DIP 02)", data["log"], "gray"),
        ("Gamma (DIP 03)", data["gamma"], "gray"),
        ("Hist Eq (DIP 05)", data["equalized"], "gray"),
        ("Gaussian Blur (DIP 06)", data["blurred"], "gray"),
        ("Canny Edges (DIP 07)", data["edges"], "gray"),
        ("Threshold (DIP 08)", data["segmented_raw"], "gray"),
        ("Morph Cleaned Mask (DIP 09)", data["mask"], "gray"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(11, 8))
    for ax, (title, img, cmap) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print("Saved DIP pipeline figure to:", save_path)
    else:
        plt.show()
    plt.close(fig)


# =====================================================================
#  FEATURE EXTRACTION (from DIP Lab 01-10 outputs)
# =====================================================================
def extract_features(image_path):
    """Extract 17 features from DIP Lab 01-10 outputs."""
    data = preprocess_and_segment(image_path)
    if data is None:
        return None

    mask = data["mask"]
    fg = mask > 0
    total_pixels = float(mask.size)
    area_pixels = float(np.sum(fg))

    if area_pixels == 0:
        fg = np.ones_like(mask, dtype=bool)
        area_pixels = total_pixels

    edges_fg = data["edges"][fg]
    edge_pixels = float(np.sum(edges_fg > 0))
    edge_density = edge_pixels / area_pixels

    r_pix = data["r"][fg]
    g_pix = data["g"][fg]
    b_pix = data["b"][fg]
    mean_r, mean_g, mean_b = float(np.mean(r_pix)), float(np.mean(g_pix)), float(np.mean(b_pix))
    std_r, std_g, std_b = float(np.std(r_pix)), float(np.std(g_pix)), float(np.std(b_pix))
    color_intensity = (mean_r + mean_g + mean_b) / 3.0

    return {
        "area_pixels": area_pixels,
        "area_ratio": area_pixels / total_pixels,
        "edge_pixels": edge_pixels,
        "edge_density": edge_density,
        "mean_r": mean_r,
        "mean_g": mean_g,
        "mean_b": mean_b,
        "std_r": std_r,
        "std_g": std_g,
        "std_b": std_b,
        "color_intensity": color_intensity,
        "gray_mean": float(np.mean(data["gray"][fg])),
        "gray_std": float(np.std(data["gray"][fg])),
        "eq_mean": float(np.mean(data["equalized"][fg])),
        "log_mean": float(np.mean(data["log"][fg])),
        "gamma_mean": float(np.mean(data["gamma"][fg])),
        "neg_mean": float(np.mean(data["negative"][fg])),
    }


def features_to_vector(feats):
    return np.array([feats[name] for name in FEATURE_NAMES])


# =====================================================================
#  DATA COLLECTION & CSV (cv2.VideoCapture + pandas)
# =====================================================================
def collect_data_from_webcam():
    """Press P=plastic, A=paper, M=metal, Q=quit."""
    for c in CLASSES:
        os.makedirs(f"data/raw/{c}", exist_ok=True)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return
    print("P=plastic  A=paper  M=metal  Q=quit")
    counters = {c: 0 for c in CLASSES}
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow("Collector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("p"):
            c = "plastic"
        elif key == ord("a"):
            c = "paper"
        elif key == ord("m"):
            c = "metal"
        elif key == ord("q"):
            break
        else:
            continue
        fn = f"data/raw/{c}/{counters[c]}.jpg"
        cv2.imwrite(fn, frame)
        counters[c] += 1
        print("Saved:", fn)
    cap.release()
    cv2.destroyAllWindows()


def build_features_csv(raw_dir="data/raw", csv_path=FEATURES_CSV):
    """Build features CSV from images in data/raw/{plastic,paper,metal}."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    rows = []
    for c in CLASSES:
        folder = os.path.join(raw_dir, c)
        if not os.path.isdir(folder):
            continue
        for fn in sorted(os.listdir(folder)):
            if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            feats = extract_features(os.path.join(folder, fn))
            if feats is None:
                continue
            row = {"filename": fn, "label": c}
            row.update(feats)
            rows.append(row)

    if not rows:
        print("No images found in data/raw/. Add images to plastic/, paper/, metal/ first.")
        return None

    df = pd.DataFrame(rows, columns=["filename", "label"] + FEATURE_NAMES)
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(df)} rows to {csv_path}")
    return df


# =====================================================================
#  SMALL STORED ML MODEL (DecisionTreeClassifier from ML Lab exp4)
# =====================================================================
def train_and_save_model(csv_path=FEATURES_CSV, model_path=MODEL_PATH):
    """Train a small ID3 Decision Tree (ML Lab exp4) and store it in models/."""
    if not os.path.exists(csv_path):
        print("CSV not found:", csv_path)
        return None

    df = pd.read_csv(csv_path)
    X = df[FEATURE_NAMES].values
    le = LabelEncoder()
    y = le.fit_transform(df["label"].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = DecisionTreeClassifier(criterion="entropy", random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"DecisionTree (ID3, exp4) Accuracy: {acc:.4f} ({acc * 100:.1f}%)")

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "label_encoder": le}, f)
    print("Stored small model to:", model_path)
    return model, le


def predict_image(image_path, model_path=MODEL_PATH):
    """Load the stored model and predict the waste class of one image."""
    if not os.path.exists(model_path):
        return {"success": False, "error": "Model not found. Run train_and_save_model() first."}

    feats = extract_features(image_path)
    if feats is None:
        return {"success": False, "error": f"Cannot load image: {image_path}"}

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    vec = features_to_vector(feats).reshape(1, -1)
    pred_idx = bundle["model"].predict(vec)[0]
    pred_label = bundle["label_encoder"].inverse_transform([pred_idx])[0]
    return {"success": True, "predicted_class": str(pred_label)}
