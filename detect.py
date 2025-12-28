"""
Real-Time Posture Detection System
Uses trained TFLite model to detect posture classes (R1-R10, W1-W10) from camera feed.
"""

import time
import threading
import sys
import subprocess
import os
import signal

# 1. SETUP LEDS IMMEDIATELY (Lightweight Import)
from pi5neo import Pi5Neo
neo = Pi5Neo('/dev/spidev0.0', 8, 800)

# --- STARTUP ANIMATION LOGIC ---
loading = True

def startup_animation():
    """Spins a Blue trail while the AI loads"""
    print("Starting LED Animation...")
    head = 0
    tail_len = 6
    
    while loading:
        neo.clear_strip()
        # Draw a "Comet" tail
        for i in range(tail_len):
            pos = (head - i) % 8
            fade = 1.0 - (i / tail_len)
            
            # ALEXA BLUE (Startup Color)
            # Max Brightness: (0, 20, 25) - Scaled down
            r = 0
            g = int(20 * fade)  
            b = int(25 * fade)
            
            neo.set_led_color(pos, r, g, b)
            
        neo.update_strip()
        head = (head + 1) % 8
        time.sleep(0.08)

    # Cleanup
    neo.clear_strip()
    neo.update_strip()

# 2. START THE ANIMATION THREAD
anim_thread = threading.Thread(target=startup_animation, daemon=True)
anim_thread.start()

# ====================================================
# 3. NOW LOAD THE HEAVY LIBRARIES (The "Slow" Part)
# ====================================================
print("Loading Heavy Libraries... (This takes time)")

import numpy as np
import cv2
import math
import joblib
from collections import deque, Counter

# --- DEFINE FLAGS FIRST (Safety Net) ---
# We set these to False immediately so they exist even if imports crash
MEDIAPIPE_AVAILABLE = False
SOUND_AVAILABLE = False
BLUETOOTH_SERVER_AVAILABLE = False
HTTP_SERVER_AVAILABLE = False

# --- TFLITE ---
try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    import tensorflow.lite as tflite

from health_monitor import PostureHealthMonitor

# --- MEDIAPIPE ---
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    print("Warning: MediaPipe not found.")

# --- WINSOUND ---
try:
    import winsound
    SOUND_AVAILABLE = True
except ImportError:
    pass

# --- BLUETOOTH ---
try:
    from bluetooth_server import create_bluetooth_server
    BLUETOOTH_SERVER_AVAILABLE = True
except ImportError:
    print("Bluetooth server not available.")

# --- HTTP SERVER ---
try:
    from http_server import create_http_server
    HTTP_SERVER_AVAILABLE = True
except Exception as e:
    # We catch 'Exception' instead of just 'ImportError'
    # in case http_server.py has a syntax error inside it.
    print(f"HTTP server error: {e}")
    HTTP_SERVER_AVAILABLE = False

# --- PROFILE MANAGER ---
PROFILE_MANAGER_AVAILABLE = False
try:
    from profile_manager import get_profile_manager
    PROFILE_MANAGER_AVAILABLE = True
except Exception as e:
    print(f"Profile manager not available: {e}")

# --- FACE AUTHENTICATOR ---
FACE_AUTH_AVAILABLE = False
try:
    from face_authenticator import get_face_authenticator, FACE_MESH_AVAILABLE
    if FACE_MESH_AVAILABLE:
        FACE_AUTH_AVAILABLE = True
except Exception as e:
    print(f"Face authenticator not available: {e}")

# --- SYSTEM STATE MANAGER ---
SYSTEM_STATE_AVAILABLE = False
try:
    from system_state_manager import (
        get_system_state_manager, SystemState, SignUpStep, reset_state_manager
    )
    SYSTEM_STATE_AVAILABLE = True
except Exception as e:
    print(f"System state manager not available: {e}")

# ====================================================
# 4. STOP ANIMATION & DEFINE HELPERS
# ====================================================
loading = False      # Tell thread to stop
anim_thread.join()   # Wait for it to finish
print("Libraries Loaded!")

# Flash Green once to say "I'm Ready!"
neo.fill_strip(0, 25, 0)
neo.update_strip()
time.sleep(0.5)
neo.clear_strip()

# --- NETWORK CHECKER THREAD ---
network_status = "DISCONNECTED"

def check_network_background():
    global network_status
    while True:
        try:
            # Check for the "Busy Connecting" flag from http_server
            if os.path.exists('/tmp/wifi_configuring'):
                # Check if we actually succeeded yet?
                output = subprocess.check_output(['ip', '-4', 'addr', 'show', 'wlan0']).decode('utf-8')
                
                # If we have a Home IP (192.x), we are done!
                if "inet" in output and "10.42.0.1" not in output:
                    os.remove('/tmp/wifi_configuring')
                    network_status = "WIFI"
                else:
                    # Still trying... keep spinning
                    network_status = "CONNECTING"
            
            else:
                # Normal Operation Checks
                output = subprocess.check_output(['ip', '-4', 'addr', 'show', 'wlan0']).decode('utf-8')
                if "10.42.0.1" in output:
                    network_status = "HOTSPOT"
                elif "inet" in output:
                    network_status = "WIFI"
                else:
                    network_status = "DISCONNECTED"
                
        except Exception:
            network_status = "DISCONNECTED"
            
        time.sleep(2)

t = threading.Thread(target=check_network_background, daemon=True)
t.start()


# ==========================================
# GEOMETRY ENGINE (Same as training)
# ==========================================
class GeometryEngine:
    """
    Handles feature extraction from 18-point skeleton keypoints.
    """
    def __init__(self):
        # MAPPING: 0:nose, 1:neck, 2:r_sh, 3:l_sh, 4:spine_mid, 5:hip_mid, 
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

    def get_pt(self, kps, name, min_visibility=0.3):
        """Safely extract x,y coordinates with visibility check."""
        idx = self.KP_MAP[name]
        if idx * 3 + 2 >= len(kps): 
            return None
        x, y, v = kps[idx*3], kps[idx*3+1], kps[idx*3+2]
        # Check visibility threshold (MediaPipe uses 0-1, training data uses 0-2)
        # Accept if visibility > threshold or if it's a valid coordinate
        if v < min_visibility and (x == 0 and y == 0):
            return None
        # Validate coordinates are reasonable (not NaN, not infinite)
        if not (np.isfinite(x) and np.isfinite(y)):
            return None
        return np.array([x, y])

    def calc_angle(self, a, b, c):
        """Calculates angle at joint b (a-b-c) with validation."""
        if a is None or b is None or c is None: 
            return -1.0
        
        # Check for valid points (not too close together)
        ba = a - b
        bc = c - b
        dist_ba = np.linalg.norm(ba)
        dist_bc = np.linalg.norm(bc)
        
        # Reject if points are too close (likely noise)
        if dist_ba < 5.0 or dist_bc < 5.0:
            return -1.0
        
        cosine_angle = np.dot(ba, bc) / (dist_ba * dist_bc + 1e-6)
        angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
        
        # Validate angle is reasonable (0-180 degrees)
        if not (0 <= angle <= 180):
            return -1.0
        
        return angle

    def calc_inclination(self, p1, p2):
        """Calculates angle relative to vertical (for Neck/Torso) with validation."""
        if p1 is None or p2 is None: 
            return -1.0
        
        delta = p2 - p1
        dist = np.linalg.norm(delta)
        
        # Reject if points are too close (likely noise)
        if dist < 5.0:
            return -1.0
        
        rad = math.atan2(delta[0], delta[1])
        angle = abs(math.degrees(rad))
        
        # Validate angle is reasonable (0-90 degrees for inclination)
        if not (0 <= angle <= 90):
            return -1.0
        
        return angle
    
    def calc_lateral_tilt(self, p1, p2):
        """Calculates lateral (side-to-side) tilt angle relative to horizontal."""
        if p1 is None or p2 is None:
            return -1.0
        
        delta = p2 - p1
        dist = np.linalg.norm(delta)
        
        # Reject if points are too close
        if dist < 5.0:
            return -1.0
        
        # Calculate angle of line relative to horizontal
        # atan2(dy, dx) gives angle from horizontal axis
        rad = math.atan2(abs(delta[1]), abs(delta[0]) + 1e-6)
        angle = abs(math.degrees(rad))
        
        # For lateral tilt, we want deviation from horizontal (0 degrees = horizontal)
        # If angle is close to 90, it means vertical (no tilt)
        # If angle is close to 0, it means horizontal (no tilt)
        # We want the deviation from perfect horizontal
        lateral_tilt = abs(90 - angle) if angle > 45 else angle
        
        # Validate (0-45 degrees for lateral tilt)
        if not (0 <= lateral_tilt <= 45):
            return -1.0
        
        return lateral_tilt

    def extract_features(self, keypoints):
        """
        Extracts the R1-R10/W1-W10 Expert Traits.
        Prioritizes Right Side (Side view) but falls back to Left.
        """
        # Get Keypoints
        neck = self.get_pt(keypoints, 'neck')
        nose = self.get_pt(keypoints, 'nose')
        ear_r = self.get_pt(keypoints, 'ear_r')
        ear_l = self.get_pt(keypoints, 'ear_l')
        ear = ear_r if ear_r is not None else ear_l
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
        
        # Calculate Angles (The "Expert Traits")
        # A. Neck Flexion (R1: <= 10deg, W1: Tech Neck) - Forward/Backward
        f_neck = self.calc_inclination(neck, ear)
        
        # A2. Head Lateral Tilt - Side-to-side tilt (NEW FEATURE)
        # Calculate using both ears if available, or nose-neck if only one ear
        f_head_tilt = -1.0
        if ear_r is not None and ear_l is not None:
            # Use both ears to calculate lateral tilt
            f_head_tilt = self.calc_lateral_tilt(ear_r, ear_l)
        elif nose is not None and neck is not None:
            # Fallback: use nose position relative to neck for lateral tilt
            # Calculate horizontal deviation
            delta = nose - neck
            if abs(delta[0]) > 5.0:  # Significant horizontal deviation
                # Calculate angle of deviation
                dist = np.linalg.norm(delta)
                if dist > 5.0:
                    # Angle from vertical (lateral tilt)
                    rad = math.atan2(abs(delta[0]), abs(delta[1]) + 1e-6)
                    f_head_tilt = abs(math.degrees(rad))
                    if f_head_tilt > 45:
                        f_head_tilt = 90 - f_head_tilt
                    if not (0 <= f_head_tilt <= 45):
                        f_head_tilt = -1.0
        
        # B. Torso/Trunk Angle (R1: 90deg, R2: Recline)
        f_trunk = self.calc_inclination(hip, sh)
        
        # C. Hip Angle (R3: Forward Tilt)
        f_hip = self.calc_angle(sh, hip, knee)
        
        # D. Knee Angle (R5: 90deg)
        f_knee = self.calc_angle(hip, knee, ankle)
        
        # E. Elbow Angle (R4: Arm Support)
        f_elbow = self.calc_angle(sh, elbow, wrist)

        # Validate features are within reasonable ranges
        # Model expects 5 features, head_tilt is used for post-processing
        features = [f_neck, f_trunk, f_hip, f_knee, f_elbow]
        
        # Check for outliers (unrealistic angles)
        valid_ranges = [
            (0, 90),   # neck (forward/backward)
            (0, 90),   # trunk
            (0, 180),  # hip
            (0, 180),  # knee
            (0, 180)   # elbow
        ]
        
        for i, (feat, (min_val, max_val)) in enumerate(zip(features, valid_ranges)):
            if feat != -1.0 and not (min_val <= feat <= max_val):
                features[i] = -1.0
        
        # Store head tilt separately for post-processing validation
        # This will be accessed via a method or stored in the detector
        # We'll return it as part of a tuple or store it in the class
        if not hasattr(self, '_head_tilt'):
            self._head_tilt = -1.0
        self._head_tilt = f_head_tilt
        
        return features
    
    def get_head_tilt(self):
        """Get the last calculated head tilt angle."""
        return getattr(self, '_head_tilt', -1.0)


# ==========================================
# MEDIAPIPE TO KEYPOINTS CONVERTER
# ==========================================
class MediaPipeConverter:
    """
    Converts MediaPipe pose landmarks to our 18-point keypoint format.
    """
    def __init__(self):
        # MediaPipe pose landmarks mapping to our format
        # MediaPipe: https://google.github.io/mediapipe/solutions/pose.html
        self.mp_to_our = {
            'nose': 0,           # MP: 0 (nose)
            'neck': None,        # Calculated from shoulders
            'r_shoulder': 12,    # MP: 12 (right_shoulder)
            'l_shoulder': 11,    # MP: 11 (left_shoulder)
            'spine_mid': None,   # Calculated
            'hip_mid': None,     # Calculated
            'hip_r': 24,         # MP: 24 (right_hip)
            'hip_l': 23,         # MP: 23 (left_hip)
            'knee_r': 26,       # MP: 26 (right_knee)
            'knee_l': 25,        # MP: 25 (left_knee)
            'ankle_r': 28,       # MP: 28 (right_ankle)
            'ankle_l': 27,       # MP: 27 (left_ankle)
            'elbow_r': 14,       # MP: 14 (right_elbow)
            'wrist_r': 16,       # MP: 16 (right_wrist)
            'elbow_l': 13,       # MP: 13 (left_elbow)
            'wrist_l': 15,       # MP: 15 (left_wrist)
            'ear_r': 8,         # MP: 8 (right_ear)
            'ear_l': 7,          # MP: 7 (left_ear)
        }

    def convert(self, landmarks, image_width, image_height):
        """
        Convert MediaPipe landmarks to our keypoint format [x, y, v, ...]
        Returns list of 54 values (18 points * 3)
        """
        keypoints = [0.0] * 54  # 18 points * 3 (x, y, visibility)
        
        # Direct mappings
        mp_landmarks = landmarks.landmark
        
        # Nose
        if len(mp_landmarks) > 0:
            keypoints[0] = mp_landmarks[0].x * image_width
            keypoints[1] = mp_landmarks[0].y * image_height
            keypoints[2] = mp_landmarks[0].visibility
        
        # Shoulders
        if len(mp_landmarks) > 12:
            # Right shoulder
            vis_r = mp_landmarks[12].visibility
            if vis_r > 0.3:
                keypoints[6] = mp_landmarks[12].x * image_width
                keypoints[7] = mp_landmarks[12].y * image_height
                keypoints[8] = vis_r
            else:
                keypoints[8] = 0.0
            # Left shoulder
            vis_l = mp_landmarks[11].visibility
            if vis_l > 0.3:
                keypoints[9] = mp_landmarks[11].x * image_width
                keypoints[10] = mp_landmarks[11].y * image_height
                keypoints[11] = vis_l
            else:
                keypoints[11] = 0.0
        
        # Neck (midpoint of shoulders)
        if len(mp_landmarks) > 12:
            neck_x = (mp_landmarks[11].x + mp_landmarks[12].x) / 2 * image_width
            neck_y = (mp_landmarks[11].y + mp_landmarks[12].y) / 2 * image_height
            neck_v = min(mp_landmarks[11].visibility, mp_landmarks[12].visibility)
            keypoints[3] = neck_x
            keypoints[4] = neck_y
            keypoints[5] = neck_v
        
        # Hips
        if len(mp_landmarks) > 24:
            # Right hip
            keypoints[18] = mp_landmarks[24].x * image_width
            keypoints[19] = mp_landmarks[24].y * image_height
            keypoints[20] = mp_landmarks[24].visibility
            # Left hip
            keypoints[21] = mp_landmarks[23].x * image_width
            keypoints[22] = mp_landmarks[23].y * image_height
            keypoints[23] = mp_landmarks[23].visibility
        
        # Hip mid (midpoint of hips)
        if len(mp_landmarks) > 24:
            hip_mid_x = (mp_landmarks[23].x + mp_landmarks[24].x) / 2 * image_width
            hip_mid_y = (mp_landmarks[23].y + mp_landmarks[24].y) / 2 * image_height
            hip_mid_v = min(mp_landmarks[23].visibility, mp_landmarks[24].visibility)
            keypoints[15] = hip_mid_x
            keypoints[16] = hip_mid_y
            keypoints[17] = hip_mid_v
        
        # Spine mid (midpoint between shoulders and hips)
        if len(mp_landmarks) > 24:
            spine_x = (mp_landmarks[11].x + mp_landmarks[12].x + mp_landmarks[23].x + mp_landmarks[24].x) / 4 * image_width
            spine_y = (mp_landmarks[11].y + mp_landmarks[12].y + mp_landmarks[23].y + mp_landmarks[24].y) / 4 * image_height
            spine_v = min(mp_landmarks[11].visibility, mp_landmarks[12].visibility, 
                         mp_landmarks[23].visibility, mp_landmarks[24].visibility)
            keypoints[12] = spine_x
            keypoints[13] = spine_y
            keypoints[14] = spine_v
        
        # Knees
        if len(mp_landmarks) > 26:
            # Right knee
            keypoints[24] = mp_landmarks[26].x * image_width
            keypoints[25] = mp_landmarks[26].y * image_height
            keypoints[26] = mp_landmarks[26].visibility
            # Left knee
            keypoints[27] = mp_landmarks[25].x * image_width
            keypoints[28] = mp_landmarks[25].y * image_height
            keypoints[29] = mp_landmarks[25].visibility
        
        # Ankles
        if len(mp_landmarks) > 28:
            # Right ankle
            keypoints[30] = mp_landmarks[28].x * image_width
            keypoints[31] = mp_landmarks[28].y * image_height
            keypoints[32] = mp_landmarks[28].visibility
            # Left ankle
            keypoints[33] = mp_landmarks[27].x * image_width
            keypoints[34] = mp_landmarks[27].y * image_height
            keypoints[35] = mp_landmarks[27].visibility
        
        # Elbows
        if len(mp_landmarks) > 14:
            # Right elbow
            keypoints[36] = mp_landmarks[14].x * image_width
            keypoints[37] = mp_landmarks[14].y * image_height
            keypoints[38] = mp_landmarks[14].visibility
            # Left elbow
            keypoints[42] = mp_landmarks[13].x * image_width
            keypoints[43] = mp_landmarks[13].y * image_height
            keypoints[44] = mp_landmarks[13].visibility
        
        # Wrists
        if len(mp_landmarks) > 16:
            # Right wrist
            keypoints[39] = mp_landmarks[16].x * image_width
            keypoints[40] = mp_landmarks[16].y * image_height
            keypoints[41] = mp_landmarks[16].visibility
            # Left wrist
            keypoints[45] = mp_landmarks[15].x * image_width
            keypoints[46] = mp_landmarks[15].y * image_height
            keypoints[47] = mp_landmarks[15].visibility
        
        # Ears
        if len(mp_landmarks) > 8:
            # Right ear
            keypoints[48] = mp_landmarks[8].x * image_width
            keypoints[49] = mp_landmarks[8].y * image_height
            keypoints[50] = mp_landmarks[8].visibility
            # Left ear
            keypoints[51] = mp_landmarks[7].x * image_width
            keypoints[52] = mp_landmarks[7].y * image_height
            keypoints[53] = mp_landmarks[7].visibility
        
        return keypoints


class PostureDetector:
    """
    Main class for real-time posture detection.
    """
    def __init__(self, model_path='posture_model_quantized.tflite', 
                 scaler_path='scaler.pkl', 
                 classes_path='classes.npy'):
        """Initialize the detector with trained model files."""
        # Load model
        self.interpreter = tflite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Load scaler and classes
        self.scaler = joblib.load(scaler_path)
        self.classes = np.load(classes_path, allow_pickle=True)
        
        # Initialize geometry engine
        self.geometry_engine = GeometryEngine()
        
        # Enhanced prediction smoothing
        self.prediction_history = deque(maxlen=15)  # Increased window
        self.confidence_history = deque(maxlen=15)  # Track confidences
        self.min_confidence_threshold = 0.3  # Minimum confidence to accept prediction
        
        # Last valid prediction (for stability)
        self.last_valid_prediction = None
        self.last_valid_confidence = 0.0
        self.stable_frame_count = 0
        
        # Head tilt tracking for post-processing
        self.last_head_tilt = -1.0
        self.head_tilt_threshold = 15.0  # Degrees - if head tilt > 15°, mark as wrong
        self.head_tilt_history = deque(maxlen=10)  # Track head tilt over frames
        
        # Posture class descriptions
        self.posture_descriptions = {
            'R1': 'Upright Neutral - Neck ≤10°, Trunk 90°, Hip 90°',
            'R2': 'Slight Recline 105-120° - Trunk-thigh 110° avg',
            'R3': 'Slight Forward Tilt - Hip 75-85°',
            'R4': 'Neutral + Arm Support - Elbow 90°',
            'R5': 'Neutral + Footrest - Knee 90°',
            'R6': 'Neutral + ≤35° Rotation - Axial twist 20-30°',
            'R7': 'Neutral + Eye-Height Monitor - Cervical 0-5°',
            'R8': 'Neutral Micro-Shift - Same angles ±3°',
            'R9': 'Sit-Stand Alternation (Seated)',
            'R10': 'Neutral + Lumbar Support - Lordosis depth ≥20mm',
            'W1': 'Thoracic Hunch - Tech Neck',
            'W2': 'Forward Head',
            'W3': 'Deep Forward Lean',
            'W4': 'Asymmetric Shoulder',
            'W5': 'Leg Crossed',
            'W6': 'Slouched',
            'W7': 'Twisted Trunk >35°',
            'W8': 'Crossed-Legs Pelvic Tilt',
            'W9': 'Excessive Recline',
            'W10': 'Monitor Too Low',
            'W11': 'Head Tilt - Lateral or Asymmetric'
        }
    
    def predict(self, keypoints, debug=False):
        """
        Predict posture class from keypoints.
        Returns: (class_name, confidence, is_correct_posture)
        
        Args:
            keypoints: List of 54 values [x, y, v, ...] for 18 points
            debug: If True, print debugging information
        """
        # Extract features
        features = self.geometry_engine.extract_features(keypoints)
        
        # Get head tilt for post-processing
        self.last_head_tilt = self.geometry_engine.get_head_tilt()
        
        if debug:
            print(f"Extracted features: {features}")
            print(f"Missing features: {features.count(-1.0)}")
            if self.last_head_tilt != -1.0:
                print(f"Head tilt: {self.last_head_tilt:.1f}°")
        
        # Check if enough features are valid
        missing_count = features.count(-1.0)
        if missing_count >= 3:
            if debug:
                print(f"Too many missing features ({missing_count}/5), skipping prediction")
            # Return last valid prediction if available (for stability)
            if self.last_valid_prediction:
                return self.last_valid_prediction, self.last_valid_confidence * 0.8, self.last_valid_prediction.startswith('R')
            return None, 0.0, None
        
        # Validate feature quality (check for reasonable values)
        valid_features = [f for f in features if f != -1.0]
        if len(valid_features) < 3:
            if debug:
                print("Not enough valid features after validation")
            if self.last_valid_prediction:
                return self.last_valid_prediction, self.last_valid_confidence * 0.8, self.last_valid_prediction.startswith('R')
            return None, 0.0, None
        
        # Scale features
        features_array = np.array(features).reshape(1, -1)
        features_scaled = self.scaler.transform(features_array)
        
        # Prepare input based on model quantization
        input_dtype = self.input_details[0]['dtype']
        if input_dtype == np.int8:
            # Quantize input
            input_scale = self.input_details[0]['quantization_parameters']['scales'][0]
            input_zero_point = self.input_details[0]['quantization_parameters']['zero_points'][0]
            input_data = (features_scaled / input_scale + input_zero_point).astype(np.int8)
        else:
            # Float32 input
            input_data = features_scaled.astype(np.float32)
        
        # Run inference
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        
        # Dequantize output if needed
        output_dtype = self.output_details[0]['dtype']
        if output_dtype == np.int8:
            output_scale = self.output_details[0]['quantization_parameters']['scales'][0]
            output_zero_point = self.output_details[0]['quantization_parameters']['zero_points'][0]
            logits = (output_data.astype(np.float32) - output_zero_point) * output_scale
        else:
            logits = output_data.astype(np.float32)
        
        # Check if output is already probabilities (sum close to 1) or logits
        # TFLite models with softmax output typically sum to ~1.0
        output_sum = np.sum(logits[0])
        if output_sum > 0.9 and output_sum < 1.1:
            # Already probabilities (softmax already applied in model)
            probabilities = logits[0]
        else:
            # Apply softmax to logits
            exp_predictions = np.exp(logits[0] - np.max(logits[0]))
            probabilities = exp_predictions / np.sum(exp_predictions)
        
        # Get predicted class
        class_idx = np.argmax(probabilities)
        confidence = float(probabilities[class_idx])
        class_name = self.classes[class_idx]
        
        if debug:
            print(f"Raw probabilities: {probabilities}")
            print(f"Top 3 predictions:")
            top3_idx = np.argsort(probabilities)[-3:][::-1]
            for idx in top3_idx:
                print(f"  {self.classes[idx]}: {probabilities[idx]:.4f}")
        
        # Check minimum confidence threshold
        if confidence < self.min_confidence_threshold:
            if debug:
                print(f"Low confidence ({confidence:.3f} < {self.min_confidence_threshold}), using last valid prediction")
            # Use last valid prediction if confidence is too low
            if self.last_valid_prediction:
                return self.last_valid_prediction, self.last_valid_confidence, self.last_valid_prediction.startswith('R')
            # If no last valid, still return but with lower confidence
            confidence = max(confidence, 0.1)
        
        # Enhanced smoothing with weighted voting
        self.prediction_history.append(class_name)
        self.confidence_history.append(confidence)
        
        if len(self.prediction_history) >= 7:
            # Weighted voting: more recent and higher confidence predictions get more weight
            recent_predictions = list(self.prediction_history)[-7:]
            recent_confidences = list(self.confidence_history)[-7:]
            
            # Calculate weighted votes
            class_votes = {}
            for i, (pred, conf) in enumerate(zip(recent_predictions, recent_confidences)):
                # Weight: confidence * recency (more recent = higher weight)
                weight = conf * (1.0 + i * 0.1)  # Recent frames get slightly more weight
                class_votes[pred] = class_votes.get(pred, 0) + weight
            
            # Get most voted class
            smoothed_class = max(class_votes.items(), key=lambda x: x[1])[0]
            
            # Get confidence for smoothed class from current probabilities
            smoothed_idx = np.where(self.classes == smoothed_class)[0][0]
            smoothed_confidence = float(probabilities[smoothed_idx])
            
            # Average with historical confidence for stability
            avg_confidence = np.mean(recent_confidences)
            confidence = (smoothed_confidence * 0.6) + (avg_confidence * 0.4)
        else:
            smoothed_class = class_name
        
        # Stability check: require consistent prediction for 3+ frames
        if smoothed_class == self.last_valid_prediction:
            self.stable_frame_count += 1
        else:
            self.stable_frame_count = 1
        
        # Only update last valid if stable for 3 frames or confidence is high
        if self.stable_frame_count >= 3 or confidence >= 0.7:
            self.last_valid_prediction = smoothed_class
            self.last_valid_confidence = confidence
        
        # Determine if correct posture (R-series) or wrong (W-series)
        is_correct = smoothed_class.startswith('R')
        
        # Post-processing: Check for head tilt
        # Track head tilt over recent frames for stability
        if self.last_head_tilt != -1.0:
            self.head_tilt_history.append(self.last_head_tilt)
        
        # Check if head tilt is consistently significant
        if len(self.head_tilt_history) >= 5:
            avg_head_tilt = np.mean(list(self.head_tilt_history))
            if avg_head_tilt > self.head_tilt_threshold:
                # Head tilt detected consistently - mark as wrong posture
                if is_correct:
                    # Override correct posture if head tilt is significant
                    smoothed_class = 'W11'  # Head Tilt
                    is_correct = False
                    # Reduce confidence slightly to indicate uncertainty
                    confidence = max(0.3, confidence * 0.8)
                    if debug:
                        print(f"⚠️ Head tilt detected: {avg_head_tilt:.1f}° (avg) - Overriding to wrong posture")
                elif debug and smoothed_class.startswith('W'):
                    print(f"Head tilt: {avg_head_tilt:.1f}° (avg) - Confirming wrong posture")
        
        return smoothed_class, confidence, is_correct

# ==========================================
# MAIN DETECTION LOOP
# ==========================================
def play_buzzer(frequency, duration):
    """Play buzzer sound with specified frequency and duration."""
    if not SOUND_AVAILABLE:
        return
    try:
        winsound.Beep(frequency, duration)
    except:
        pass  # Silently fail if sound not available

def detect_realtime(camera_id=0, debug=False, health_monitoring=True, bluetooth_enabled=False, http_enabled=False, http_port=5000):
    """
    Real-time posture detection with 'Stopwatch' style Recovery Mode.
    Visual: Cyan Progress Bar (Correct) vs Fast Red Blink (Wrong/No Pose).
    """
    if not MEDIAPIPE_AVAILABLE:
        print("Error: MediaPipe is required for real-time detection.")
        return
    
    # --- INITIALIZATION ---
    try:
        detector = PostureDetector()
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Initialize health monitor
    health_monitor = None
    if health_monitoring:
        health_monitor = PostureHealthMonitor()
        print("Health monitoring enabled!")

    # Initialize Profile Manager and apply active profile settings
    profile_manager = None
    if PROFILE_MANAGER_AVAILABLE:
        try:
            profile_manager = get_profile_manager()
            active_profile = profile_manager.get_active_profile()
            if active_profile and health_monitor:
                health_monitor.apply_profile_settings(active_profile['settings'])
                print(f"Profile '{active_profile['name']}' settings applied!")

            # Register callback for profile switches
            def on_profile_switch(new_profile):
                if new_profile and health_monitor:
                    health_monitor.apply_profile_settings(new_profile['settings'])
                    print(f"Switched to profile: {new_profile['name']}")

            profile_manager.register_callback(on_profile_switch)
            print("Profile Manager initialized!")
        except Exception as e:
            print(f"Profile Manager initialization failed: {e}")

    # Initialize Face Authenticator
    face_authenticator = None
    if FACE_AUTH_AVAILABLE:
        try:
            face_authenticator = get_face_authenticator()
            # Load enrolled face from active profile
            if profile_manager:
                active_profile = profile_manager.get_active_profile()
                if active_profile:
                    embedding_json = profile_manager.get_face_embedding(active_profile['id'])
                    if embedding_json:
                        face_authenticator.set_enrolled_embedding(embedding_json)
                        print(f"Face authentication loaded for profile: {active_profile['name']}")
                    else:
                        print(f"No face enrolled for profile: {active_profile['name']}")

                # Register callback to update face auth on profile switch
                def on_profile_switch_face(new_profile):
                    if new_profile and face_authenticator:
                        face_authenticator.reset_auth_state()
                        embedding_json = profile_manager.get_face_embedding(new_profile['id'])
                        face_authenticator.set_enrolled_embedding(embedding_json)
                        print(f"Face authentication updated for: {new_profile['name']}")

                profile_manager.register_callback(on_profile_switch_face)
            print("Face Authenticator initialized!")
        except Exception as e:
            print(f"Face Authenticator initialization failed: {e}")
            face_authenticator = None

    # Initialize System State Manager
    state_manager = None
    if SYSTEM_STATE_AVAILABLE and profile_manager and face_authenticator:
        try:
            state_manager = get_system_state_manager(profile_manager, face_authenticator)
            print(f"System State Manager initialized! Current state: {state_manager.current_state.value}")

            # Check if we need to do first-run setup
            if state_manager.current_state == SystemState.FIRST_RUN:
                print("=== FIRST RUN: Please create a profile via the dashboard ===")
                neo.fill_strip(25, 25, 0)  # Yellow - waiting for setup
                neo.update_strip()
        except Exception as e:
            print(f"System State Manager initialization failed: {e}")
            state_manager = None

    # Initialize Servers
    bluetooth_server = None
    if bluetooth_enabled and BLUETOOTH_SERVER_AVAILABLE:
        bluetooth_server = create_bluetooth_server(port=1)
        if bluetooth_server: print("Bluetooth server enabled!")

    http_server = None
    if http_enabled and HTTP_SERVER_AVAILABLE:
        http_server = create_http_server(port=http_port)
        if http_server:
            import threading
            server_thread = threading.Thread(
                target=http_server.start_server,
                kwargs={'debug': debug},
                daemon=True
            )
            server_thread.start()
            print(f"HTTP server enabled on port {http_port}")
    
    # Initialize MediaPipe
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    pose = mp_pose.Pose(min_detection_confidence=0.6, min_tracking_confidence=0.6, model_complexity=1, smooth_landmarks=True)
    converter = MediaPipeConverter()
    
    # Initialize camera
    cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_id}")
        return
    
    print("\n=== Real-Time Posture Detection Started ===")
    
    frame_count = 0
    last_alarm_time = 0
    
    # Safety Exit
    def graceful_exit(signum, frame): raise KeyboardInterrupt("System Exit")
    signal.signal(signal.SIGTERM, graceful_exit)
    signal.signal(signal.SIGINT, graceful_exit)

    # Face authentication state tracking
    face_auth_status = {'authenticated': True, 'message': '', 'bbox': None}  # Default to authenticated if no face auth
    last_face_auth_display = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            frame_count += 1
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame.shape[:2]

            # ==================== STATE MACHINE PROCESSING ====================
            allow_posture = True
            allow_logging = True
            state_message = ""

            if state_manager and face_authenticator:
                # Analyze frame for faces (multi-face detection)
                face_results = face_authenticator.analyze_frame(frame)

                # Process through state manager
                state_result = state_manager.process_frame(frame, face_results)
                allow_posture = state_result.get('allow_posture', False)
                allow_logging = state_result.get('allow_logging', False)
                state_message = state_result.get('message', '')
                current_system_state = state_result.get('state', 'unknown')

                # Draw all detected faces with colors
                frame = face_authenticator.draw_all_faces(frame, face_results)

                # Display system state and message
                if current_system_state == 'first_run':
                    cv2.putText(frame, "FIRST RUN - Create profile in dashboard",
                               (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    neo.fill_strip(25, 25, 0)  # Yellow
                    neo.update_strip()
                elif current_system_state == 'sign_up':
                    cv2.putText(frame, f"SIGNUP: {state_message}",
                               (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
                    neo.fill_strip(0, 0, 25)  # Blue
                    neo.update_strip()
                elif current_system_state == 'profile_select':
                    cv2.putText(frame, "Select a profile in dashboard",
                               (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    neo.fill_strip(25, 25, 0)  # Yellow
                    neo.update_strip()
                elif current_system_state == 'multi_person_blocked':
                    cv2.putText(frame, state_message,
                               (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    cv2.putText(frame, "POSTURE DETECTION PAUSED",
                               (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    # Red flashing for multiple people
                    if (frame_count % 10) < 5:
                        neo.fill_strip(50, 0, 0)
                    else:
                        neo.fill_strip(25, 0, 0)
                    neo.update_strip()
                elif current_system_state == 'no_match_pause':
                    cv2.putText(frame, state_message,
                               (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                    cv2.putText(frame, "POSTURE DETECTION PAUSED",
                               (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                    neo.fill_strip(25, 10, 0)  # Orange
                    neo.update_strip()
                elif current_system_state == 'active_profile_locked':
                    # Show verified status
                    profile_name = state_manager.get_status().get('active_profile', {}).get('name', 'Unknown')
                    cv2.putText(frame, f"Locked: {profile_name} - {state_message}",
                               (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # Skip to next frame if posture not allowed
                if not allow_posture:
                    cv2.imshow('Posture Detection', frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                    continue

            # Legacy face auth fallback (if state manager not available)
            elif face_authenticator and face_authenticator.enrolled_embedding is not None:
                verification_result = face_authenticator.verify_face(frame)
                if verification_result['status'] not in ['skipped', 'locked']:
                    face_auth_status = verification_result
                    last_face_auth_display = time.time()
                elif verification_result['status'] == 'locked':
                    face_auth_status['authenticated'] = True

                if face_auth_status.get('bbox') and (time.time() - last_face_auth_display) < 3:
                    frame = face_authenticator.draw_face_box(
                        frame,
                        face_auth_status['bbox'],
                        face_auth_status['authenticated']
                    )

                auth_color = (0, 255, 0) if face_auth_status['authenticated'] else (0, 0, 255)
                auth_text = "Verified" if face_auth_status['authenticated'] else "Not Verified"
                cv2.putText(frame, auth_text, (w - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, auth_color, 2)

                if not face_auth_status.get('authenticated', True):
                    cv2.putText(frame, "Posture detection paused - Face not verified",
                               (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                    neo.fill_strip(25, 25, 0)
                    neo.update_strip()
                    cv2.imshow('Posture Detection', frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                    continue

            # ==================== POSTURE DETECTION ====================
            results = pose.process(frame_rgb)

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                keypoints = converter.convert(results.pose_landmarks, w, h)
                class_name, confidence, is_correct = detector.predict(keypoints, debug=debug)
                is_wrong = class_name and class_name.startswith('W')

                # Only update health monitor and log data if allowed by state manager
                if health_monitoring and class_name:
                    if allow_logging:
                        health_monitor.update_posture(class_name, confidence)
                    alarm_info = health_monitor.check_alarms()
                    current_time = time.time()
                    if 'previous_state' not in locals(): previous_state = 'NORMAL'
                    if alarm_info['state'] != previous_state:
                        print(f"State changed: {previous_state} -> {alarm_info['state']}")
                        # Force immediate update to dashboard
                        if http_server:
                            rec_report = health_monitor.get_recovery_report()
                            http_server.update_recovery_report(rec_report)
                        previous_state = alarm_info['state']
                    # ========================
                    # Update Dashboard Stats (Time & Score) every ~1 second (30 frames)
                    if http_server and (frame_count % 30 == 0):
                        summary = health_monitor.get_session_summary()
                        http_server.update_summary(summary)
                    # ==================================
                    
                    if bluetooth_server and bluetooth_server.is_connected:
                        bluetooth_server.update_realtime_data({"posture_class": class_name, "confidence": confidence, "is_correct": is_correct, "timestamp": current_time, "slot_info": health_monitor.get_slot_info(), "alarm_info": alarm_info})
                    if http_server:
                        http_server.update_realtime_data({"posture_class": class_name, "confidence": confidence, "is_correct": is_correct, "timestamp": current_time, "slot_info": health_monitor.get_slot_info(), "alarm_info": alarm_info})

                    # --- VISUAL & AUDIO FEEDBACK ---
                    if alarm_info['state'] == 'RECOVERY_5MIN':
                        progress = alarm_info.get('recovery_progress', 0)
                        
                        # VISIBLE TIMER ON SCREEN
                        seconds_done = int(progress * 300)
                        cv2.putText(frame, f"RECOVERY: {int(progress*100)}% ({seconds_done}/300s)", (20, 230), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                        if is_correct:
                            # Cyan Progress Bar
                            leds_to_fill = int(progress * 8)
                            neo.clear_strip()
                            for i in range(8):
                                if i < leds_to_fill: neo.set_led_color(i, 0, 25, 25)
                                elif i == leds_to_fill:
                                    if (frame_count % 10) < 5: neo.set_led_color(i, 0, 10, 10) 
                            neo.update_strip()
                        else:
                            # Panic Mode
                            if (frame_count % 6) < 3: neo.fill_strip(50, 0, 0)
                            else: neo.clear_strip()
                            neo.update_strip()
                            if (current_time - last_alarm_time) >= 2:
                                for _ in range(3): play_buzzer(1000, 200); time.sleep(0.1)
                                last_alarm_time = current_time

                    elif alarm_info['level'] == 1 or (alarm_info['active'] and alarm_info['level'] == 1):
                         # ... (Keep Soft Alarm Logic) ...
                         if is_correct:
                            if (frame_count % 20) < 10: neo.fill_strip(0, 25, 0)
                            else: neo.clear_strip()
                            neo.update_strip()
                         else:
                            if (frame_count % 20) < 10: neo.fill_strip(50, 0, 0)
                            else: neo.clear_strip()
                            neo.update_strip()
                            if (current_time - last_alarm_time) >= 5:
                                play_buzzer(1000, 200); last_alarm_time = current_time

                    else:
                        if is_correct: neo.fill_strip(0, 25, 0)
                        else: neo.fill_strip(25, 0, 0)
                        neo.update_strip()

                    # ... (inside detect_realtime loop) ...

                    # OSD Overlays
                    state_text = alarm_info['state']
                    cv2.putText(frame, f"State: {state_text}", (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # RED OVERLAY & BORDER LOGIC
                    if alarm_info['red_intensity'] > 0:
                        red_intensity = alarm_info['red_intensity']
                        
                        # 1. Red Overlay (Tint the screen)
                        overlay = frame.copy()
                        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, int(255 * red_intensity)), -1)
                        # Blend: 30% opacity * intensity
                        alpha = red_intensity * 0.3 
                        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
                        
                        # 2. Red Border (Thicker in Hard Alarm/Recovery)
                        base_thickness = 5
                        if alarm_info['state'] == 'RECOVERY_5MIN' or alarm_info['level'] == 2:
                            # HARD ALARM: Very Thick Border (20px)
                            border_thickness = 20 
                        else:
                            # SOFT ALARM: Standard Border
                            border_thickness = int(base_thickness + (red_intensity * 10))
                            
                        # Draw the border
                        cv2.rectangle(frame, (0, 0), (w-1, h-1), (0, 0, 255), border_thickness)

            # ---------------------------------------------------------
            # 2. NO POSE DETECTED
            # ---------------------------------------------------------
            else:
                cv2.putText(frame, "No pose detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                # Check Alarm Status
                alarm_active = False
                alarm_level = 0
                
                if health_monitoring and health_monitor:
                    current_alarm = health_monitor.check_alarms()
                    if current_alarm['active'] or current_alarm['state'] == 'RECOVERY_5MIN':
                        alarm_active = True
                        alarm_level = current_alarm['level']
                        # If in Recovery mode but no alarm active (just timer running), treat as Hard Alarm potential
                        if current_alarm['state'] == 'RECOVERY_5MIN' and not current_alarm['active']:
                             alarm_level = 2

                # --- LED LOGIC FOR NO POSE ---
                if alarm_active:
                    # CASE A: SOFT ALARM (Level 1) -> Slow Red Blink
                    if alarm_level == 1:
                        if (frame_count % 20) < 10: 
                            neo.fill_strip(50, 0, 0) # Red
                        else: 
                            neo.clear_strip()
                    
                    # CASE B: HARD ALARM (Level 2) -> Fast Red Blink
                    else:
                        if (frame_count % 6) < 3: 
                            neo.fill_strip(50, 0, 0) # Red
                        else: 
                            neo.clear_strip()
                    neo.update_strip()

                else:
                    # CASE C: NORMAL STATE (Show Network Status)
                    # Assuming 'network_status' is a global variable. 
                    # If it's passed as an argument, remove 'globals()' check.
                    current_net_status = globals().get('network_status', 'UNKNOWN')
                    
                    if current_net_status == "CONNECTING":
                        # Cyan Spinner
                        t_spin = time.time()
                        head = int((t_spin * 15) % 8) 
                        neo.clear_strip()
                        for i in range(4):
                            pos = (head - i) % 8
                            fade = 1.0 - (i / 4.0)
                            neo.set_led_color(pos, 0, int(25 * fade), int(25 * fade))
                        neo.update_strip()
                    
                    elif current_net_status == "HOTSPOT":
                        neo.fill_strip(25, 6, 0) # Orange
                        neo.update_strip()
                    
                    elif current_net_status == "WIFI":
                        neo.fill_strip(0, 0, 25) # Blue
                        neo.update_strip()
                    
                    else:
                        # Default if unknown (Magenta)
                        neo.fill_strip(25, 0, 25) # Blue
                        neo.update_strip()

            cv2.putText(frame, f"Frame: {frame_count}", (w - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if http_server:
                try:
                    ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    if ret: http_server.update_frame(buffer.tobytes())
                except: pass

    except Exception as e: print(f"\nStopping: {e}")
    finally:
        print("\n=== SHUTDOWN SEQUENCE ===")
        
        # 1. TURN OFF LEDS
        try: 
            neo.clear_strip()
            neo.update_strip() 
        except: pass

        # 2. RELEASE CAMERA
        if 'cap' in locals() and cap.isOpened(): 
            cap.release()

        # 3. STOP SERVERS
        if 'bluetooth_server' in locals() and bluetooth_server: 
            bluetooth_server.stop_server()

        # 4. === SAVE SESSION DATA (THIS WAS MISSING) ===
        if 'health_monitoring' in locals() and health_monitoring and 'health_monitor' in locals():
            try:
                print("Saving health report...")
                filename = health_monitor.save_session()
                print(f"Report saved to: {filename}")
                
                # Verify daily data update
                summary = health_monitor.get_session_summary()
                print(f"Session Duration: {summary['session_duration_minutes']:.1f} min")
                
            except Exception as e:
                print(f"Error saving session: {e}")
        # ===============================================

        print("Detection stopped successfully.")      
def detect_from_keypoints(keypoints):
    """
    Detect posture from manually provided keypoints.
    Useful for testing or when using other pose estimation methods.
    
    Args:
        keypoints: List of 54 values [x, y, v, x, y, v, ...] for 18 points
    
    Returns:
        (class_name, confidence, is_correct_posture)
    """
    detector = PostureDetector()
    return detector.predict(keypoints)


if __name__ == "__main__":
    import sys
    import os
    
    # Check if model files exist
    if not os.path.exists('posture_model_quantized.tflite'):
        print("Error: posture_model_quantized.tflite not found!")
        print("Please run train_advanced_posture_nn.py first to generate the model.")
        sys.exit(1)
    
    if not os.path.exists('scaler.pkl'):
        print("Error: scaler.pkl not found!")
        sys.exit(1)
    
    if not os.path.exists('classes.npy'):
        print("Error: classes.npy not found!")
        sys.exit(1)
    
    # Parse arguments
    camera_id = 0
    debug = False
    bluetooth_enabled = False
    http_enabled = False
    http_port = 5000
    
    for arg in sys.argv[1:]:
        if arg == '--debug' or arg == '-d':
            debug = True
        elif arg == '--bluetooth' or arg == '-b':
            bluetooth_enabled = True
        elif arg == '--http' or arg == '-h':
            http_enabled = True
        elif arg.startswith('--port='):
            http_port = int(arg.split('=')[1])
        elif arg.isdigit():
            camera_id = int(arg)
    
    if debug:
        print("Debug mode enabled. Press 'd' during detection to toggle debug output.")
    
    if bluetooth_enabled:
        print("Bluetooth streaming enabled for mobile app (Raspberry Pi only).")
    
    if http_enabled:
        print(f"HTTP/WebSocket streaming enabled. Open http://YOUR_IP:{http_port} in phone browser.")
    
    # Enable health monitoring by default
    detect_realtime(camera_id, debug=debug, health_monitoring=True, 
                    bluetooth_enabled=bluetooth_enabled, 
                    http_enabled=http_enabled, 
                    http_port=http_port)

