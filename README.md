# Waste Segmentation and Classification (DIP Lab 01-10 + ID3 Decision Tree)

Automated waste segmentation and classification system built in Python using **Digital Image Processing (DIP Lab 01–10)** operations and an **ID3 Decision Tree** (`criterion="entropy"`).

**Repository:** [https://github.com/iblamesomeone/waste-segmentation-and-classification](https://github.com/iblamesomeone/waste-segmentation-and-classification)

---

## Project Metadata
- **Author:** Lakshit Singhvi (`24BCON0111`)
- **Section / Year:** Section DA, 3rd Year (5th Semester)
- **Course:** B.Tech in CSE (Specialisation in AI & Data Science)
- **Subject:** Digital Image Processing
- **Submitted To:** Dr. Bhavna Sharma
- **Institution:** JECRC University, Jaipur

---

## Pipeline Overview
1. **DIP Lab 01–10 Segmentation (`waste_lib.py`)**:
   - **DIP 04**: Resize to `400 × 300` (`cv2.resize`)
   - **DIP 06**: Gaussian spatial filtering (`5 × 5` kernel)
   - **DIP 01, 02, 03, 05**: Negative, Log, Gamma (`γ = 0.5`), and Histogram Equalization
   - **DIP 07**: Canny Edge Detection (`100`, `200`) on equalized image
   - **DIP 08 + 09**: Binary Thresholding (`T = 127`) with bright-background inversion + Morphological Opening (`5 × 5` erosion + dilation)
   - **DIP 10**: BGR channel splitting (`cv2.split`)
2. **Feature Extraction (`extract_features`)**:
   - Extracts **17 foreground-masked features** (`area_pixels`, `area_ratio`, `edge_pixels`, `edge_density`, BGR means/stds, `color_intensity`, grayscale stats, and DIP transform means) into `data/processed/features.csv`.
3. **Classification (`train_and_save_model`, `predict_image`)**:
   - Trains an entropy-based `DecisionTreeClassifier` on a 70/30 split (`random_state=42`) over `36` images (`12` plastic, `12` paper, `12` metal) and saves the bundle to `models/waste_model.pkl`.

---

## Quick Start
```bash
git clone https://github.com/iblamesomeone/waste-segmentation-and-classification.git
cd waste-segmentation-and-classification
pip install -r requirements.txt
python3 main.py
```

## Project Structure
```text
waste-segmentation-and-classification/
├── main.py                                  # 4-stage pipeline runner
├── waste_lib.py                             # DIP 01-10 + feature extraction + ID3 ML
├── requirements.txt                         # numpy, opencv-python, pandas, scikit-learn, matplotlib
├── Waste_Segmentation_Project_Report.pdf    # 27-page technical project report
├── data/
│   ├── raw/{plastic,paper,metal}/           # 36 curated images (12 per class)
│   ├── samples/plastic_bottle.jpg           # Reference test sample
│   └── processed/
│       ├── dip_pipeline.png                 # 3x3 DIP pipeline visualization
│       ├── features.csv                     # 36x19 extracted feature dataset
│       └── report_figures/                  # Report diagrams & evaluation plots
├── models/
│   └── waste_model.pkl                      # Serialized ID3 Decision Tree + LabelEncoder
└── Reference/
    ├── DIP Lab/                             # Practicals 01-10
    └── ML Lab/                              # Experiments 1-11 + face_detection.py
```
# waste-segmentation-and-classification
