"""
PocketTwin — AI-Based Machine Surface Fault Diagnosis
======================================================
Detects surface defects in machine components using
MobileNetV2 + TensorFlow. Supports both image file
input and live webcam capture.

Author : A R Partha Sarathy
"""

import os
import sys
import argparse
import logging
from utils.logger import setup_logger
from utils.detector import FaultDetector

logger = setup_logger("PocketTwin")


def print_banner():
    print("""
╔══════════════════════════════════════════════════╗
║         PocketTwin — Fault Diagnosis AI          ║
║     Surface Defect Detection using MobileNetV2   ║
╚══════════════════════════════════════════════════╝
""")


def main():
    print_banner()

    parser = argparse.ArgumentParser(description="PocketTwin Surface Fault Detector")
    parser.add_argument("--image",   type=str, help="Path to image file for analysis")
    parser.add_argument("--camera",  action="store_true", help="Use webcam to capture image")
    parser.add_argument("--train",   action="store_true", help="Train model on dataset in data/")
    parser.add_argument("--report",  action="store_true", help="Show last diagnosis report")
    args = parser.parse_args()

    detector = FaultDetector()

    if args.train:
        logger.info("Starting model training...")
        detector.train()

    elif args.image:
        if not os.path.exists(args.image):
            logger.error(f"Image not found: {args.image}")
            sys.exit(1)
        logger.info(f"Analysing image: {args.image}")
        detector.predict_from_file(args.image)

    elif args.camera:
        logger.info("Opening webcam for image capture...")
        detector.predict_from_camera()

    elif args.report:
        detector.show_report()

    else:
        # Interactive mode
        logger.info("No argument provided. Running in interactive mode.")
        print("\nWhat would you like to do?")
        print("  1. Analyse an image file")
        print("  2. Capture from webcam")
        print("  3. Train model")
        print("  4. View report")
        print("  Q. Quit")

        choice = input("\nEnter choice: ").strip().lower()

        if choice == "1":
            path = input("Enter image path: ").strip()
            if os.path.exists(path):
                detector.predict_from_file(path)
            else:
                logger.error(f"File not found: {path}")

        elif choice == "2":
            detector.predict_from_camera()

        elif choice == "3":
            detector.train()

        elif choice == "4":
            detector.show_report()

        elif choice == "q":
            print("Goodbye!")
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()
