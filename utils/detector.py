"""
utils/detector.py
==================
Core fault detection engine using MobileNetV2 (Transfer Learning).
- Trains on labelled images (good / defective)
- Predicts surface faults from image files or webcam
- Saves reports to logs/
"""

import os
import json
import logging
import numpy as np
from datetime import datetime

logger = logging.getLogger("PocketTwin")

# Lazy imports — only load TF when needed
def _import_tf():
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
    from tensorflow.keras.models import Model, load_model
    from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
    return (tf, MobileNetV2, preprocess_input, Dense, GlobalAveragePooling2D,
            Dropout, Model, load_model, ImageDataGenerator,
            img_to_array, load_img, ModelCheckpoint, EarlyStopping)

IMG_SIZE    = (224, 224)
MODEL_PATH  = "models/pockettwin_model.keras"
LABELS_PATH = "models/class_labels.json"
REPORT_PATH = "logs/diagnosis_report.json"
DATA_DIR    = "data"

# Fault classes — extend as needed
DEFAULT_CLASSES = ["good", "defective"]


class FaultDetector:

    def __init__(self):
        self.model       = None
        self.class_names = self._load_class_labels()

    # ── Label Management ──────────────────────────────────────────────────────

    def _load_class_labels(self) -> list:
        if os.path.exists(LABELS_PATH):
            with open(LABELS_PATH) as f:
                return json.load(f)
        return DEFAULT_CLASSES

    def _save_class_labels(self, labels: list):
        os.makedirs("models", exist_ok=True)
        with open(LABELS_PATH, "w") as f:
            json.dump(labels, f)

    # ── Model ─────────────────────────────────────────────────────────────────

    def _load_model(self):
        if self.model is not None:
            return True

        (tf, MobileNetV2, preprocess_input, Dense, GlobalAveragePooling2D,
         Dropout, Model, load_model, *_) = _import_tf()

        if os.path.exists(MODEL_PATH):
            logger.info("Loading saved model...")
            self.model = load_model(MODEL_PATH)
            logger.info("Model loaded successfully.")
            return True
        else:
            logger.warning("No trained model found. Please run with --train first.")
            logger.info("Using demo mode with random confidence scores.")
            return False

    def _build_model(self, num_classes: int):
        (tf, MobileNetV2, preprocess_input, Dense, GlobalAveragePooling2D,
         Dropout, Model, load_model, *_) = _import_tf()

        base = MobileNetV2(
            weights="imagenet",
            include_top=False,
            input_shape=(224, 224, 3)
        )
        # Freeze base layers
        base.trainable = False

        x = base.output
        x = GlobalAveragePooling2D()(x)
        x = Dropout(0.3)(x)
        x = Dense(128, activation="relu")(x)
        x = Dropout(0.2)(x)
        output = Dense(num_classes, activation="softmax")(x)

        model = Model(inputs=base.input, outputs=output)
        model.compile(
            optimizer="adam",
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
        return model

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self):
        """
        Train MobileNetV2 on images in data/ folder.
        Expected structure:
            data/
              good/       ← images of non-defective parts
              defective/  ← images of defective parts
        """
        (tf, MobileNetV2, preprocess_input, Dense, GlobalAveragePooling2D,
         Dropout, Model, load_model, ImageDataGenerator,
         img_to_array, load_img, ModelCheckpoint, EarlyStopping) = _import_tf()

        if not os.path.exists(DATA_DIR):
            logger.error(f"Data directory '{DATA_DIR}' not found.")
            logger.info("Create data/good/ and data/defective/ folders and add images.")
            return

        train_gen = ImageDataGenerator(
            preprocessing_function=preprocess_input,
            validation_split=0.2,
            rotation_range=20,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
        )

        train_data = train_gen.flow_from_directory(
            DATA_DIR,
            target_size=IMG_SIZE,
            batch_size=16,
            class_mode="categorical",
            subset="training",
        )

        val_data = train_gen.flow_from_directory(
            DATA_DIR,
            target_size=IMG_SIZE,
            batch_size=16,
            class_mode="categorical",
            subset="validation",
        )

        self.class_names = list(train_data.class_indices.keys())
        self._save_class_labels(self.class_names)
        logger.info(f"Classes found: {self.class_names}")

        num_classes = len(self.class_names)
        self.model = self._build_model(num_classes)

        os.makedirs("models", exist_ok=True)
        callbacks = [
            ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor="val_accuracy"),
            EarlyStopping(patience=5, restore_best_weights=True),
        ]

        logger.info("Training started. This may take a few minutes...")
        history = self.model.fit(
            train_data,
            validation_data=val_data,
            epochs=20,
            callbacks=callbacks,
        )

        final_acc = history.history["val_accuracy"][-1]
        logger.info(f"Training complete. Validation Accuracy: {final_acc:.2%}")
        logger.info(f"Model saved to {MODEL_PATH}")

    # ── Prediction ────────────────────────────────────────────────────────────

    def _preprocess_image(self, image_path: str):
        (tf, _, preprocess_input, _, _, _,
         _, _, _, img_to_array, load_img, _, _) = _import_tf()

        img = load_img(image_path, target_size=IMG_SIZE)
        arr = img_to_array(img)
        arr = preprocess_input(arr)
        return np.expand_dims(arr, axis=0)

    def _predict(self, image_path: str) -> dict:
        model_loaded = self._load_model()

        if model_loaded and self.model is not None:
            img_array = self._preprocess_image(image_path)
            predictions = self.model.predict(img_array, verbose=0)[0]
            predicted_idx = int(np.argmax(predictions))
            confidence = float(predictions[predicted_idx])
            label = self.class_names[predicted_idx]
        else:
            # Demo mode — simulated output for testing without training
            logger.info("[DEMO MODE] Simulating prediction (train model for real results)")
            import random
            label = random.choice(self.class_names)
            confidence = round(random.uniform(0.70, 0.98), 4)
            predicted_idx = self.class_names.index(label)

        result = {
            "image":      os.path.basename(image_path),
            "prediction": label,
            "confidence": f"{confidence:.2%}",
            "status":     "FAULT DETECTED" if label != "good" else "NO FAULT",
            "timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "all_scores": {
                self.class_names[i]: f"{float(predictions[i]):.2%}"
                for i in range(len(self.class_names))
            } if model_loaded and self.model is not None else {},
        }
        return result

    def _print_result(self, result: dict):
        status_color = "🔴 ALERT" if result["status"] == "FAULT DETECTED" else "🟢 OK"
        print(f"""
┌─────────────────────────────────────────────┐
│           DIAGNOSIS RESULT                  │
├─────────────────────────────────────────────┤
│  Image      : {result['image']:<30}│
│  Status     : {status_color:<30}│
│  Prediction : {result['prediction']:<30}│
│  Confidence : {result['confidence']:<30}│
│  Time       : {result['timestamp']:<30}│
└─────────────────────────────────────────────┘""")

        if result["all_scores"]:
            print("\n  Class Scores:")
            for cls, score in result["all_scores"].items():
                bar_len = int(float(score.strip("%")) / 5)
                bar = "█" * bar_len
                print(f"    {cls:<15} {score:<8} {bar}")

        print()
        self._save_report(result)

    def _save_report(self, result: dict):
        os.makedirs("logs", exist_ok=True)
        reports = []
        if os.path.exists(REPORT_PATH):
            with open(REPORT_PATH) as f:
                try:
                    reports = json.load(f)
                except Exception:
                    reports = []

        reports.append(result)
        with open(REPORT_PATH, "w") as f:
            json.dump(reports, f, indent=2)

        logger.info(f"Report saved to {REPORT_PATH}")

    def predict_from_file(self, image_path: str):
        logger.info(f"Processing: {image_path}")
        result = self._predict(image_path)
        self._print_result(result)

    def predict_from_camera(self):
        import cv2
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            logger.error("Could not open webcam.")
            return

        logger.info("Webcam open. Press SPACE to capture, Q to quit.")
        captured_path = "test_images/captured.jpg"
        os.makedirs("test_images", exist_ok=True)

        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            cv2.putText(frame, "SPACE = capture | Q = quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("PocketTwin — Capture", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                cv2.imwrite(captured_path, frame)
                logger.info(f"Image captured: {captured_path}")
                break
            elif key == ord("q"):
                cap.release()
                cv2.destroyAllWindows()
                return

        cap.release()
        cv2.destroyAllWindows()
        self.predict_from_file(captured_path)

    def show_report(self):
        if not os.path.exists(REPORT_PATH):
            print("No diagnosis reports found yet.")
            return

        with open(REPORT_PATH) as f:
            reports = json.load(f)

        print(f"\n{'='*50}")
        print(f"  Diagnosis History — {len(reports)} record(s)")
        print(f"{'='*50}")
        for i, r in enumerate(reports[-10:], 1):  # last 10
            status_icon = "🔴" if r["status"] == "FAULT DETECTED" else "🟢"
            print(f"  {i:02d}. {status_icon} {r['prediction']:<12} {r['confidence']:<8} | {r['image']} | {r['timestamp']}")
        print(f"{'='*50}\n")
