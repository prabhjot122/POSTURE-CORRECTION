import json
import glob
import numpy as np
import pandas as pd
import math
import os
import joblib

# Deep Learning Imports
import tensorflow as tf
import tensorflow_model_optimization as tfmot  # For Pruning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. ADVANCED GEOMETRY ENGINE
# ==========================================
class GeometryEngine:
    """
    Handles feature extraction from your specific 18-point skeleton JSONs.
    """
    def __init__(self):
        # MAPPING BASED ON YOUR UPLOADED JSONs
        # 0:nose, 1:neck, 2:r_sh, 3:l_sh, 4:spine_mid, 5:hip_mid, 
        # 6:hip_r, 7:hip_l, 8:knee_r, 9:knee_l, 10:ank_r, 11:ank_l,
        # 12:elb_r, 13:wrist_r, 14:elb_l, 15:wrist_l, 16:ear_r, 17:ear_l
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
        """Safely extract x,y coordinates."""
        idx = self.KP_MAP[name]
        # Check bounds (JSON is flat list [x,y,v, x,y,v...])
        if idx * 3 + 2 >= len(kps): return None
        x, y, v = kps[idx*3], kps[idx*3+1], kps[idx*3+2]
        if v == 0 and x == 0 and y == 0: return None # Visibility check
        return np.array([x, y])

    def calc_angle(self, a, b, c):
        """Calculates angle at joint b (a-b-c)."""
        if a is None or b is None or c is None: return -1.0
        ba = a - b
        bc = c - b
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

    def calc_inclination(self, p1, p2):
        """Calculates angle relative to vertical (for Neck/Torso)."""
        if p1 is None or p2 is None: return -1.0
        delta = p2 - p1
        # atan2(dx, dy) gives angle from vertical axis
        rad = math.atan2(delta[0], delta[1])
        return abs(math.degrees(rad))
    
    def calc_lateral_tilt(self, p1, p2):
        """Calculates lateral (side-to-side) tilt angle relative to horizontal."""
        if p1 is None or p2 is None:
            return -1.0
        
        delta = p2 - p1
        dist = np.linalg.norm(delta)
        
        if dist < 5.0:
            return -1.0
        
        # Calculate angle of line relative to horizontal
        rad = math.atan2(abs(delta[1]), abs(delta[0]) + 1e-6)
        angle = abs(math.degrees(rad))
        
        # Deviation from horizontal
        lateral_tilt = abs(90 - angle) if angle > 45 else angle
        
        if not (0 <= lateral_tilt <= 45):
            return -1.0
        
        return lateral_tilt

    def extract_features(self, keypoints):
        """
        Extracts the R1-R10/W1-W10 Expert Traits.
        Prioritizes Right Side (Side view) but falls back to Left.
        """
        # 1. Get Keypoints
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
        
        # 2. Calculate Angles (The "Expert Traits")
        
        # A. Neck Flexion (R1: <= 10deg, W1: Tech Neck)
        # Vector: Neck -> Ear vs Vertical
        f_neck = self.calc_inclination(neck, ear)
        
        # B. Torso/Trunk Angle (R1: 90deg, R2: Recline)
        # Vector: Hip -> Shoulder vs Vertical
        f_trunk = self.calc_inclination(hip, sh)
        
        # C. Hip Angle (R3: Forward Tilt)
        # Joint: Shoulder - Hip - Knee
        f_hip = self.calc_angle(sh, hip, knee)
        
        # D. Knee Angle (R5: 90deg)
        # Joint: Hip - Knee - Ankle
        f_knee = self.calc_angle(hip, knee, ankle)
        
        # E. Elbow Angle (R4: Arm Support)
        # Joint: Shoulder - Elbow - Wrist
        f_elbow = self.calc_angle(sh, elbow, wrist)

        # Return Feature Vector
        return [f_neck, f_trunk, f_hip, f_knee, f_elbow]

# ==========================================
# 2. DATA INGESTION PIPELINE
# ==========================================
def load_all_data():
    engine = GeometryEngine()
    all_data = []
    all_labels = []
    
    # Find all json files in current directory
    json_files = glob.glob("*.json")
    print(f"Found {len(json_files)} dataset files: {json_files}")
    
    for j_path in json_files:
        print(f"Processing {j_path}...")
        with open(j_path, 'r') as f:
            content = json.load(f)
        
        # Create ID-to-Name map (e.g., 28 -> "W1")
        cat_map = {c['id']: c['name'] for c in content['categories']}
        
        for ann in content['annotations']:
            cat_id = ann['category_id']
            label = cat_map.get(cat_id, "Unknown")
            
            # Filter: We only want R-series and W-series
            if label.startswith('R') or label.startswith('W'):
                feats = engine.extract_features(ann['keypoints'])
                
                # Quality Control: Drop if >3 features are missing (-1.0) (now 6 features total)
                if feats.count(-1.0) < 4:
                    all_data.append(feats)
                    all_labels.append(label)

    print(f"Total valid samples extracted: {len(all_data)}")
    return np.array(all_data), np.array(all_labels)

# ==========================================
# 3. MODEL ARCHITECTURE & OPTIMIZATION
# ==========================================
def create_model(input_dim, num_classes):
    """
    Creates a Neural Network optimized for Pruning.
    Structure: Input -> Dense -> Dropout -> Dense -> Output
    """
    model = tf.keras.Sequential([
        # Hidden Layer 1 (input_shape specified in first layer)
        tf.keras.layers.Dense(64, activation='relu', input_shape=(input_dim,)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.2), # Prevents overfitting on small datasets
        
        # Hidden Layer 2
        tf.keras.layers.Dense(32, activation='relu'),
        
        # Output Layer
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    return model

def train_and_optimize():
    # 1. Prepare Data
    X, y_raw = load_all_data()
    
    if len(X) == 0:
        print("Error: No data found. Check JSON files.")
        return

    # Encode Labels (R1->0, W1->1, etc.)
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    num_classes = len(encoder.classes_)
    print(f"Classes found: {encoder.classes_}")
    
    # Save Classes for Pi
    np.save('classes.npy', encoder.classes_)

    # Scale Features (CRITICAL for Neural Networks)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    # Save Scaler for Pi
    joblib.dump(scaler, 'scaler.pkl')

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # 2. Build & Prune Model
    base_model = create_model(X_train.shape[1], num_classes)
    
    # PRUNING CONFIGURATION
    # This gradually zeroes out 50% of weights during training
    pruning_schedule = tfmot.sparsity.keras.PolynomialDecay(
        initial_sparsity=0.0, final_sparsity=0.50,
        begin_step=0, end_step=1000
    )
    
    model_for_pruning = tfmot.sparsity.keras.prune_low_magnitude(
        base_model, 
        pruning_schedule=pruning_schedule
    )

    model_for_pruning.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # 3. Train
    print("--- Starting Training with Pruning ---")
    callbacks = [
        tfmot.sparsity.keras.UpdatePruningStep(),
        tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)
    ]
    
    history = model_for_pruning.fit(
        X_train, y_train,
        epochs=150,
        batch_size=16,
        validation_split=0.15,
        callbacks=callbacks,
        verbose=1
    )

    # 4. Evaluate
    print("\n--- Performance Analysis ---")
    y_pred = np.argmax(model_for_pruning.predict(X_test), axis=1)
    print(classification_report(y_test, y_pred, labels=range(num_classes), target_names=encoder.classes_))

    # 5. Export & Quantize (Distillation/Compression)
    print("\n--- Optimizing for Raspberry Pi (Quantization) ---")
    
    # Strip pruning wrappers to get a clean Keras model
    final_model = tfmot.sparsity.keras.strip_pruning(model_for_pruning)
    
    # Convert to TFLite with Int8 Quantization
    converter = tf.lite.TFLiteConverter.from_keras_model(final_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Representative dataset for full integer quantization
    def representative_dataset():
        for data in X_train[:100]:
            yield [data.astype(np.float32).reshape(1, -1)]
            
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    tflite_quant_model = converter.convert()

    # Save Files
    with open('posture_model_quantized.tflite', 'wb') as f:
        f.write(tflite_quant_model)
        
    print("Success! Files generated for Pi:")
    print("1. posture_model_quantized.tflite (The Brain)")
    print("2. scaler.pkl (The Math)")
    print("3. classes.npy (The Labels)")

if __name__ == "__main__":
    train_and_optimize()