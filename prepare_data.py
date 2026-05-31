"""
prepare_data.py
================
Helper script to set up the training data folder structure
and download a sample dataset for testing.

Run this before training:
    python prepare_data.py
"""

import os
import urllib.request
import zipfile
import logging

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("DataPrep")


def create_folder_structure():
    """Create the expected data folder structure."""
    folders = [
        "data/good",
        "data/defective",
        "test_images",
        "models",
        "logs",
    ]
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        logger.info(f"Created: {folder}/")


def print_instructions():
    print("""
╔══════════════════════════════════════════════════════════════╗
║              DATA PREPARATION GUIDE                          ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Folder structure created:                                   ║
║                                                              ║
║    data/                                                     ║
║      good/        ← Add images of NORMAL machine parts      ║
║      defective/   ← Add images of FAULTY machine parts      ║
║                                                              ║
║  Recommended: 50-200 images per class for good results       ║
║                                                              ║
║  FREE DATASETS you can use:                                  ║
║  • MVTec AD Dataset: https://www.mvtec.com/company/research  ║
║  • Kaggle Surface Defect: search "surface defect detection"  ║
║  • NEU Surface Defect Database (Google it)                   ║
║                                                              ║
║  Once images are added, run:                                 ║
║    python main.py --train                                    ║
║                                                              ║
║  Then test with:                                             ║
║    python main.py --image test_images/sample.jpg             ║
║    python main.py --camera                                   ║
╚══════════════════════════════════════════════════════════════╝
""")


def generate_demo_images():
    """
    Generate simple synthetic demo images for testing
    without needing a real dataset.
    Uses numpy + OpenCV to create dummy good/defective images.
    """
    try:
        import cv2
        import numpy as np

        logger.info("Generating synthetic demo images for testing...")

        # Good images — clean uniform surface
        for i in range(10):
            img = np.ones((224, 224, 3), dtype=np.uint8) * 180
            noise = np.random.randint(0, 15, (224, 224, 3), dtype=np.uint8)
            img = cv2.add(img, noise)
            cv2.imwrite(f"data/good/good_{i+1:02d}.jpg", img)

        # Defective images — surface with scratches/spots
        for i in range(10):
            img = np.ones((224, 224, 3), dtype=np.uint8) * 180
            noise = np.random.randint(0, 15, (224, 224, 3), dtype=np.uint8)
            img = cv2.add(img, noise)
            # Add simulated defects (dark scratches)
            for _ in range(np.random.randint(2, 6)):
                x1, y1 = np.random.randint(0, 200, 2)
                x2, y2 = x1 + np.random.randint(10, 50), y1 + np.random.randint(2, 8)
                cv2.rectangle(img, (x1, y1), (x2, y2), (30, 30, 30), -1)
            cv2.imwrite(f"data/defective/defective_{i+1:02d}.jpg", img)

        logger.info("Demo images generated: 10 good + 10 defective")
        logger.info("NOTE: These are synthetic. Use real machine images for production.")

    except ImportError:
        logger.warning("OpenCV not installed. Skipping demo image generation.")
        logger.info("Install with: pip install opencv-python")


if __name__ == "__main__":
    create_folder_structure()
    generate_demo_images()
    print_instructions()
