"""
Face Authentication Module for Posture Detection System
Uses MediaPipe Face Mesh for face detection and embedding generation.
Provides face enrollment and verification capabilities.
"""

import numpy as np
import json
from typing import Optional, Tuple, List, Dict
from collections import deque
import time

# Try to import MediaPipe
try:
    import mediapipe as mp
    FACE_MESH_AVAILABLE = True
except ImportError:
    FACE_MESH_AVAILABLE = False
    print("Warning: MediaPipe not available for face authentication")

# Configuration defaults
DEFAULT_CONFIG = {
    'verification_frequency': 5.0,      # Verify every N seconds
    'similarity_threshold': 0.75,       # Cosine similarity threshold for match
    'temporal_window_size': 5,          # Number of consecutive matches needed
    'lock_duration': 10.0,              # Seconds to maintain lock after verification
    'min_face_confidence': 0.7,         # Minimum face detection confidence
    'embedding_landmarks': [             # Key landmark indices for embedding
        # Face contour
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        # Eyebrows
        70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
        # Eyes
        33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
        # Nose
        1, 2, 98, 327, 4, 5, 195, 197,
        # Mouth
        61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
        # Jaw
        172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397
    ]
}


class FaceAuthenticator:
    """
    Handles face enrollment and verification for user profiles.
    Uses MediaPipe Face Mesh for robust facial landmark detection.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize face authenticator with optional config."""
        if not FACE_MESH_AVAILABLE:
            raise RuntimeError("MediaPipe is required for face authentication")
        
        self.config = DEFAULT_CONFIG.copy()
        if config:
            self.config.update(config)
        
        # Initialize MediaPipe Face Mesh - support up to 5 faces for multi-person detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=5,  # Detect up to 5 faces
            refine_landmarks=True,
            min_detection_confidence=self.config['min_face_confidence'],
            min_tracking_confidence=0.5
        )

        # State tracking
        self.enrolled_embedding: Optional[np.ndarray] = None
        self.last_verification_time: float = 0
        self.is_authenticated: bool = False
        self.auth_lock_time: float = 0

        # Temporal smoothing - sliding window
        self.auth_history = deque(maxlen=self.config['temporal_window_size'])
        self.winning_index = 0  # Counts consecutive successful matches

        # Multi-face tracking
        self.last_matched_bbox: Optional[Tuple[int, int, int, int]] = None

        # Drawing utilities
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
    
    def detect_face(self, frame) -> Tuple[bool, Optional[object], Optional[Tuple]]:
        """
        Detect face in frame and return landmarks (first face only).
        Returns: (face_detected, landmarks, bounding_box)
        """
        if frame is None:
            return False, None, None

        # Convert BGR to RGB
        rgb_frame = frame[:, :, ::-1] if len(frame.shape) == 3 else frame

        results = self.face_mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            return False, None, None

        landmarks = results.multi_face_landmarks[0]

        # Calculate bounding box
        h, w = frame.shape[:2]
        x_coords = [lm.x * w for lm in landmarks.landmark]
        y_coords = [lm.y * h for lm in landmarks.landmark]

        bbox = (
            int(min(x_coords)),
            int(min(y_coords)),
            int(max(x_coords)),
            int(max(y_coords))
        )

        return True, landmarks, bbox

    def detect_all_faces(self, frame) -> List[Dict]:
        """
        Detect all faces in frame and return landmarks for each.
        Returns: List of dicts with {landmarks, bbox, embedding}
        """
        if frame is None:
            return []

        # Convert BGR to RGB
        rgb_frame = frame[:, :, ::-1] if len(frame.shape) == 3 else frame

        results = self.face_mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            return []

        h, w = frame.shape[:2]
        faces = []

        for landmarks in results.multi_face_landmarks:
            # Calculate bounding box
            x_coords = [lm.x * w for lm in landmarks.landmark]
            y_coords = [lm.y * h for lm in landmarks.landmark]

            bbox = (
                int(min(x_coords)),
                int(min(y_coords)),
                int(max(x_coords)),
                int(max(y_coords))
            )

            # Extract embedding
            embedding = self.extract_embedding(landmarks)

            faces.append({
                'landmarks': landmarks,
                'bbox': bbox,
                'embedding': embedding
            })

        return faces

    def analyze_frame(self, frame) -> Dict:
        """
        Analyze frame for multiple faces and match against enrolled face.

        Returns:
            Dict with:
                - faces_detected: int
                - matched_face: bool (True if exactly one match found)
                - match_similarity: float (best match similarity)
                - face_bboxes: list of all face bounding boxes
                - matched_bbox: bbox of the matched face (or None)
                - best_match_index: index of best matching face (or -1)
        """
        result = {
            'faces_detected': 0,
            'matched_face': False,
            'match_similarity': 0.0,
            'face_bboxes': [],
            'matched_bbox': None,
            'best_match_index': -1,
            'all_similarities': []
        }

        faces = self.detect_all_faces(frame)
        result['faces_detected'] = len(faces)
        result['face_bboxes'] = [f['bbox'] for f in faces]

        if len(faces) == 0 or self.enrolled_embedding is None:
            return result

        # Compare all faces against enrolled embedding
        similarities = []
        for face in faces:
            if face['embedding'] is not None:
                sim = self.compute_similarity(self.enrolled_embedding, face['embedding'])
                similarities.append(sim)
            else:
                similarities.append(0.0)

        result['all_similarities'] = similarities

        # Find best match above threshold
        threshold = self.config['similarity_threshold']
        matches_above_threshold = [(i, s) for i, s in enumerate(similarities) if s >= threshold]

        if len(matches_above_threshold) == 1:
            # Exactly one match - this is the ideal case
            best_idx, best_sim = matches_above_threshold[0]
            result['matched_face'] = True
            result['match_similarity'] = best_sim
            result['matched_bbox'] = faces[best_idx]['bbox']
            result['best_match_index'] = best_idx
            self.last_matched_bbox = faces[best_idx]['bbox']
        elif len(matches_above_threshold) > 1:
            # Multiple matches - ambiguous, pick best but flag it
            best_idx, best_sim = max(matches_above_threshold, key=lambda x: x[1])
            result['matched_face'] = True  # We found a match
            result['match_similarity'] = best_sim
            result['matched_bbox'] = faces[best_idx]['bbox']
            result['best_match_index'] = best_idx
            result['ambiguous'] = True  # Flag ambiguity
            self.last_matched_bbox = faces[best_idx]['bbox']
        else:
            # No matches above threshold
            # Find best similarity anyway for display purposes
            if similarities:
                best_idx = np.argmax(similarities)
                result['match_similarity'] = similarities[best_idx]
                result['best_match_index'] = best_idx

        return result
    
    def extract_embedding(self, landmarks) -> Optional[np.ndarray]:
        """
        Extract face embedding from landmarks.
        Uses normalized 3D coordinates of key facial landmarks.
        """
        if landmarks is None:
            return None
        
        embedding_parts = []
        
        for idx in self.config['embedding_landmarks']:
            if idx < len(landmarks.landmark):
                lm = landmarks.landmark[idx]
                embedding_parts.extend([lm.x, lm.y, lm.z])
        
        if len(embedding_parts) == 0:
            return None
        
        embedding = np.array(embedding_parts, dtype=np.float32)
        
        # Normalize embedding
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    def compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings."""
        if emb1 is None or emb2 is None:
            return 0.0

        # Ensure same length
        min_len = min(len(emb1), len(emb2))
        emb1 = emb1[:min_len]
        emb2 = emb2[:min_len]

        dot_product = np.dot(emb1, emb2)
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(dot_product / (norm1 * norm2))

    def enroll_face(self, frame) -> Tuple[bool, Optional[np.ndarray], str]:
        """
        Enroll a face from the given frame.
        Returns: (success, embedding, message)
        """
        face_detected, landmarks, bbox = self.detect_face(frame)

        if not face_detected:
            return False, None, "No face detected. Please position your face in the camera."

        embedding = self.extract_embedding(landmarks)

        if embedding is None:
            return False, None, "Could not extract face features. Please try again."

        self.enrolled_embedding = embedding
        return True, embedding, "Face enrolled successfully!"

    def set_enrolled_embedding(self, embedding_data):
        """Set enrolled embedding from stored data (JSON or array)."""
        if embedding_data is None:
            self.enrolled_embedding = None
            return

        if isinstance(embedding_data, str):
            embedding_data = json.loads(embedding_data)

        if isinstance(embedding_data, list):
            self.enrolled_embedding = np.array(embedding_data, dtype=np.float32)
        elif isinstance(embedding_data, np.ndarray):
            self.enrolled_embedding = embedding_data.astype(np.float32)
        else:
            self.enrolled_embedding = None

    def verify_face(self, frame, force: bool = False) -> Dict:
        """
        Verify face against enrolled embedding.
        Returns verification result with status and details.
        """
        current_time = time.time()

        # Check if we're still in lock period
        if not force and self.is_authenticated:
            if current_time - self.auth_lock_time < self.config['lock_duration']:
                return {
                    'status': 'locked',
                    'authenticated': True,
                    'message': 'User authenticated (locked)',
                    'similarity': 1.0,
                    'bbox': None
                }

        # Check verification frequency
        if not force and (current_time - self.last_verification_time) < self.config['verification_frequency']:
            return {
                'status': 'skipped',
                'authenticated': self.is_authenticated,
                'message': 'Verification not due yet',
                'similarity': 0.0,
                'bbox': None
            }

        self.last_verification_time = current_time

        # Check if we have enrolled embedding
        if self.enrolled_embedding is None:
            return {
                'status': 'no_enrollment',
                'authenticated': False,
                'message': 'No face enrolled for this profile',
                'similarity': 0.0,
                'bbox': None
            }

        # Detect face in current frame
        face_detected, landmarks, bbox = self.detect_face(frame)

        if not face_detected:
            self._update_auth_history(False)
            return {
                'status': 'no_face',
                'authenticated': False,
                'message': 'No face detected',
                'similarity': 0.0,
                'bbox': None
            }

        # Extract embedding and compare
        current_embedding = self.extract_embedding(landmarks)
        similarity = self.compute_similarity(self.enrolled_embedding, current_embedding)

        is_match = similarity >= self.config['similarity_threshold']
        self._update_auth_history(is_match)

        # Update authentication status based on temporal smoothing
        if self.winning_index >= self.config['temporal_window_size']:
            self.is_authenticated = True
            self.auth_lock_time = current_time
        elif self.winning_index <= -self.config['temporal_window_size']:
            self.is_authenticated = False

        return {
            'status': 'verified' if is_match else 'mismatch',
            'authenticated': self.is_authenticated,
            'message': f'Match: {similarity:.2%}' if is_match else f'No match: {similarity:.2%}',
            'similarity': similarity,
            'bbox': bbox,
            'winning_index': self.winning_index
        }

    def _update_auth_history(self, is_match: bool):
        """Update authentication history and winning index."""
        self.auth_history.append(is_match)

        if is_match:
            self.winning_index = max(0, self.winning_index) + 1
        else:
            self.winning_index = min(0, self.winning_index) - 1

        # Clamp winning index
        max_val = self.config['temporal_window_size'] * 2
        self.winning_index = max(-max_val, min(max_val, self.winning_index))

    def draw_face_box(self, frame, bbox, authenticated: bool):
        """Draw bounding box around face with authentication status color."""
        if bbox is None or frame is None:
            return frame

        import cv2
        color = (0, 255, 0) if authenticated else (0, 0, 255)  # Green or Red
        thickness = 2

        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Add label
        label = "Authenticated" if authenticated else "Not Authenticated"
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 2)

        return frame

    def draw_all_faces(self, frame, face_results: Dict):
        """
        Draw all detected faces with appropriate colors.

        Args:
            frame: The video frame
            face_results: Results from analyze_frame()

        Returns:
            Frame with face boxes drawn
        """
        if frame is None:
            return frame

        import cv2

        face_bboxes = face_results.get('face_bboxes', [])
        matched_idx = face_results.get('best_match_index', -1)
        matched_face = face_results.get('matched_face', False)
        similarities = face_results.get('all_similarities', [])

        for i, bbox in enumerate(face_bboxes):
            x1, y1, x2, y2 = bbox

            if i == matched_idx and matched_face:
                # This is the matched face - green
                color = (0, 255, 0)
                label = f"Matched: {similarities[i]:.0%}"
                thickness = 3
            else:
                # Unmatched face - red
                color = (0, 0, 255)
                sim_text = f"{similarities[i]:.0%}" if i < len(similarities) else "?"
                label = f"Other: {sim_text}"
                thickness = 2

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                       0.5, color, 2)

        return frame

    def reset_auth_state(self):
        """Reset authentication state (for profile switch)."""
        self.is_authenticated = False
        self.auth_lock_time = 0
        self.auth_history.clear()
        self.winning_index = 0
        self.enrolled_embedding = None

    def get_auth_status(self) -> Dict:
        """Get current authentication status."""
        return {
            'authenticated': self.is_authenticated,
            'winning_index': self.winning_index,
            'has_enrollment': self.enrolled_embedding is not None,
            'lock_remaining': max(0, self.config['lock_duration'] -
                                  (time.time() - self.auth_lock_time)) if self.is_authenticated else 0
        }

    @staticmethod
    def embedding_to_json(embedding: np.ndarray) -> str:
        """Convert embedding to JSON string for storage."""
        if embedding is None:
            return None
        return json.dumps(embedding.tolist())

    @staticmethod
    def embedding_from_json(json_str: str) -> Optional[np.ndarray]:
        """Convert JSON string back to embedding array."""
        if json_str is None:
            return None
        try:
            data = json.loads(json_str)
            return np.array(data, dtype=np.float32)
        except (json.JSONDecodeError, TypeError):
            return None


# Singleton instance for global access
_face_authenticator_instance: Optional[FaceAuthenticator] = None


def get_face_authenticator(config: Optional[Dict] = None) -> FaceAuthenticator:
    """Get or create the FaceAuthenticator singleton instance."""
    global _face_authenticator_instance
    if _face_authenticator_instance is None:
        _face_authenticator_instance = FaceAuthenticator(config)
    return _face_authenticator_instance

