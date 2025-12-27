import json
import glob
import numpy as np
import pandas as pd
import math
import os
import joblib

# Deep Learning Imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. ADVANCED GEOMETRY ENGINE (Original)
# ==========================================
class GeometryEngine:
    """
    Handles feature extraction from your specific 18-point skeleton JSONs.
    """
    def __init__(self):
        self.KP_MAP = {
            'nose': 0, 'neck': 1, 
            'r_shoulder': 2, 'l_shoulder': 3, 
            'spine_mid': 4, 'hip_mid': 5, 
            'hip_r': 6, 'hip_l': 7, 
            'knee_r': 8, 'knee_l': 9, 
            'ankle_r': 10, 'ankle_l': 11,
            'elbow_r': 12, 'wrist_r': 13, 
            'elbow_l': 14, 'wrist_l': 15,
            'ear_r': 16, 'ear_l': 17
        }

    def get_pt(self, kps, name):
        idx = self.KP_MAP[name]
        if idx * 3 + 2 >= len(kps): return None
        x, y, v = kps[idx*3], kps[idx*3+1], kps[idx*3+2]
        if v == 0 and x == 0 and y == 0: return None
        return np.array([x, y])

    def calc_angle(self, a, b, c):
        if a is None or b is None or c is None: return -1.0
        ba = a - b
        bc = c - b
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

    def calc_inclination(self, p1, p2):
        if p1 is None or p2 is None: return -1.0
        delta = p2 - p1
        rad = math.atan2(delta[0], delta[1])
        return abs(math.degrees(rad))
    
    def calc_lateral_tilt(self, p1, p2):
        if p1 is None or p2 is None:
            return -1.0
        delta = p2 - p1
        dist = np.linalg.norm(delta)
        if dist < 5.0:
            return -1.0
        rad = math.atan2(abs(delta[1]), abs(delta[0]) + 1e-6)
        angle = abs(math.degrees(rad))
        lateral_tilt = abs(90 - angle) if angle > 45 else angle
        if not (0 <= lateral_tilt <= 45):
            return -1.0
        return lateral_tilt

    def extract_features(self, keypoints):
        neck = self.get_pt(keypoints, 'neck')
        ear_r = self.get_pt(keypoints, 'ear_r')
        ear = ear_r if ear_r is not None else self.get_pt(keypoints, 'ear_l')
        sh_r = self.get_pt(keypoints, 'r_shoulder')
        sh = sh_r if sh_r is not None else self.get_pt(keypoints, 'l_shoulder')
        hip_r = self.get_pt(keypoints, 'hip_r')
        hip = hip_r if hip_r is not None else self.get_pt(keypoints, 'hip_l')
        knee_r = self.get_pt(keypoints, 'knee_r')
        knee = knee_r if knee_r is not None else self.get_pt(keypoints, 'knee_l')
        ankle_r = self.get_pt(keypoints, 'ankle_r')
        ankle = ankle_r if ankle_r is not None else self.get_pt(keypoints, 'ankle_l')
        elbow_r = self.get_pt(keypoints, 'elbow_r')
        elbow = elbow_r if elbow_r is not None else self.get_pt(keypoints, 'elbow_l')
        wrist_r = self.get_pt(keypoints, 'wrist_r')
        wrist = wrist_r if wrist_r is not None else self.get_pt(keypoints, 'wrist_l')
        
        f_neck = self.calc_inclination(neck, ear)
        f_trunk = self.calc_inclination(hip, sh)
        f_hip = self.calc_angle(sh, hip, knee)
        f_knee = self.calc_angle(hip, knee, ankle)
        f_elbow = self.calc_angle(sh, elbow, wrist)

        return [f_neck, f_trunk, f_hip, f_knee, f_elbow]

# ==========================================
# 2. DATA INGESTION PIPELINE (Original)
# ==========================================
def load_all_data():
    engine = GeometryEngine()
    all_data = []
    all_labels = []
    
    # Files are explicitly provided in the user's session:
    json_files = ["r1_r2_r3.json", "r4_r6_r7.json", "w1_w2_w3.json", "w7_w8.json"]
    print(f"Found {len(json_files)} dataset files: {json_files}")
    
    for j_path in json_files:
        print(f"Processing {j_path}...")
        # WARNING: This assumes files are available locally. 
        # For this execution context, we are relying on prior knowledge 
        # of the file content based on the original request.
        
        # --- File Loading Mock (Using provided content from original request) ---
        if j_path == "r1_r2_r3.json":
            with open("r1_r2_r3.json", 'r') as f:
                content = json.load(f)
        elif j_path == "r4_r6_r7.json":
             with open("r4_r6_r7.json", 'r') as f:
                content = json.load(f)
        elif j_path == "w1_w2_w3.json":
             with open("w1_w2_w3.json", 'r') as f:
                content = json.load(f)
        elif j_path == "w7_w8.json":
             with open("w7_w8.json", 'r') as f:
                content = json.load(f)
        else:
             continue # Skip any other files if not found
        # ---------------------------------------------------------------------

        cat_map = {c['id']: c['name'] for c in content['categories']}
        
        for ann in content['annotations']:
            cat_id = ann['category_id']
            label = cat_map.get(cat_id, "Unknown")
            
            if label.startswith('R') or label.startswith('W'):
                feats = engine.extract_features(ann['keypoints'])
                
                if feats.count(-1.0) < 4:
                    all_data.append(feats)
                    all_labels.append(label)

    print(f"Total valid samples extracted: {len(all_data)}")
    return np.array(all_data), np.array(all_labels)


# ==========================================
# 3. MODEL ARCHITECTURE (Simplified)
# ==========================================
def create_model(input_dim, num_classes):
    """
    Creates a Neural Network without pruning dependence.
    """
    model = keras.Sequential([
        # Hidden Layer 1 (input_shape specified in first layer)
        layers.Dense(64, activation='relu', input_shape=(input_dim,)),
        layers.BatchNormalization(),
        layers.Dropout(0.2), # Prevents overfitting on small datasets
        
        # Hidden Layer 2
        layers.Dense(32, activation='relu'),
        
        # Output Layer
        layers.Dense(num_classes, activation='softmax')
    ])
    return model
def train_and_quantize():
    # 1. Prepare Data
    X, y_raw = load_all_data()
    
    if len(X) == 0:
        print("Error: No data found. Check JSON files.")
        return

    # Encode Labels
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    num_classes = len(encoder.classes_)
    print(f"Classes found: {encoder.classes_}")
    
    # Save Classes for Pi
    np.save('classes.npy', encoder.classes_)

    # Scale Features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    # Save Scaler for Pi
    joblib.dump(scaler, 'scaler.pkl')

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # 2. Build & Compile Model (Standard Keras)
    model = create_model(X_train.shape[1], num_classes)
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # 3. Train
    print("--- Starting Standard Keras Training (Epochs: 150) ---")
    
    history = model.fit(
        X_train, y_train,
        epochs=150,
        batch_size=16,
        validation_split=0.15,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)],
        verbose=1
    )

    # 4. Evaluate
    print("\n--- Performance Analysis ---")
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {acc*100:.2f}%")
    
    y_pred = np.argmax(model.predict(X_test), axis=1)
    print(classification_report(y_test, y_pred, labels=range(num_classes), target_names=encoder.classes_))

    # 5. Export & Quantize (Post-Training Quantization)
    print("\n--- Optimizing for Raspberry Pi (Post-Training Quantization) ---")
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Representative dataset for full integer quantization (CRITICAL for Pi speed)
    def representative_dataset():
        for data in X_train[:100]:
            # Ensure input is float32 for the converter
            yield [data.astype(np.float32).reshape(1, -1)]
            
    converter.representative_dataset = representative_dataset
    # Specify INT8 input/output for fully quantized model
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    try:
        tflite_quant_model = converter.convert()
    except Exception as e:
        print(f"Full INT8 quantization failed ({e}). Falling back to Float16 conversion.")
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        # Skip full INT8 conversion if it failed
        tflite_quant_model = converter.convert()


    # Save Files
    with open('posture_model_quantized.tflite', 'wb') as f:
        f.write(tflite_quant_model)
        
    print("\nSuccess! Files regenerated for Pi:")
    print("1. posture_model_quantized.tflite (The Brain)")
    print("2. scaler.pkl (The Math)")
    print("3. classes.npy (The Labels)")


if __name__ == "__main__":
    train_and_quantize()
