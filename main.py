"""
main.py  —  Waste Segmentation & Classification (DIP Lab 01-10 + small stored ML model).
"""
import os
import waste_lib as wl

IMAGE_PATH = "data/samples/plastic_bottle.jpg"


def run_all():
    print("=" * 55)
    print("WASTE SEGMENTATION & CLASSIFICATION (DIP LAB)")
    print("=" * 55)

    # 1. DIP Lab 01-10 Segmentation & Visualization
    print("\n[1/4] Running DIP Lab 01-10 segmentation pipeline...")
    data = wl.preprocess_and_segment(IMAGE_PATH)
    if data is None:
        print("Cannot load image:", IMAGE_PATH)
        return

    os.makedirs("data/processed", exist_ok=True)
    wl.show_dip_pipeline(IMAGE_PATH, save_path="data/processed/dip_pipeline.png")

    # 2. Extract DIP features
    print("\n[2/4] Extracting features from segmented waste mask...")
    feats = wl.extract_features(IMAGE_PATH)
    for name in wl.FEATURE_NAMES:
        print(f"  {name:18s}: {feats[name]:.4f}")

    # 3. Build features CSV from data/raw/
    print("\n[3/4] Building features CSV from data/raw/...")
    df = wl.build_features_csv()
    if df is None and not os.path.exists(wl.FEATURES_CSV):
        print("Skipping training: add images to data/raw/{plastic,paper,metal}/.")
        return

    # 4. Train, store, and predict with the small ML Lab model
    print("\n[4/4] Training & storing small model -> models/waste_model.pkl...")
    wl.train_and_save_model()
    result = wl.predict_image(IMAGE_PATH)
    print("Prediction for", IMAGE_PATH, "->", result)


if __name__ == "__main__":
    run_all()
