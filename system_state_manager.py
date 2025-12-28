"""
System State Manager for Face-Based Authentication
Handles state machine: FIRST_RUN → SIGN_UP → ACTIVE_PROFILE_LOCKED → MULTI_PERSON_BLOCKED → RESET
"""

from enum import Enum
from typing import Optional, Dict, Any, Callable, List
import time
import threading


class SystemState(Enum):
    """System states for face-based authentication flow."""
    FIRST_RUN = "first_run"              # No profiles exist, need to create first profile
    SIGN_UP = "sign_up"                  # Creating new profile and enrolling face
    PROFILE_SELECT = "profile_select"    # Choosing which profile to activate
    ACTIVE_PROFILE_LOCKED = "active_profile_locked"  # Locked to active profile, processing posture
    NO_MATCH_PAUSE = "no_match_pause"    # No matching face found, posture paused
    MULTI_PERSON_BLOCKED = "multi_person_blocked"  # Multiple people detected, blocked
    RESET = "reset"                      # System reset in progress


class SignUpStep(Enum):
    """Steps within the SIGN_UP state."""
    ENTER_NAME = "enter_name"
    POSITION_FACE = "position_face"
    CAPTURING = "capturing"
    PROCESSING = "processing"
    COMPLETE = "complete"
    FAILED = "failed"


class SystemStateManager:
    """
    Manages the authentication state machine for the posture detection system.
    Ensures proper state transitions and enforces face verification rules.
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, profile_manager=None, face_authenticator=None):
        if hasattr(self, '_initialized') and self._initialized:
            return
        
        self.profile_manager = profile_manager
        self.face_authenticator = face_authenticator
        
        # State tracking
        self._current_state = SystemState.FIRST_RUN
        self._previous_state = None
        self._signup_step = SignUpStep.ENTER_NAME
        self._active_profile_id: Optional[int] = None
        
        # Frame analysis results
        self._last_frame_info: Dict[str, Any] = {
            'faces_detected': 0,
            'matched_face': None,
            'match_similarity': 0.0,
            'face_bboxes': [],
            'matched_bbox': None,
            'message': '',
            'timestamp': 0
        }
        
        # Callbacks for state changes
        self._state_callbacks: List[Callable] = []
        
        # Configuration
        self.config = {
            'min_signup_frames': 10,       # Minimum frames for face enrollment
            'signup_timeout': 30,          # Seconds before signup times out
            'no_match_timeout': 10,        # Seconds before warning escalates
        }
        
        self._initialized = True
        
        # Determine initial state
        self._determine_initial_state()
    
    def _determine_initial_state(self):
        """Determine the initial state based on existing profiles."""
        if self.profile_manager is None:
            self._current_state = SystemState.FIRST_RUN
            return
        
        profile_count = self.profile_manager.get_profile_count()
        
        if profile_count == 0:
            self._current_state = SystemState.FIRST_RUN
        else:
            # Check if there's an active profile with face enrolled
            active = self.profile_manager.get_active_profile()
            if active and self.profile_manager.is_face_enrolled(active['id']):
                self._current_state = SystemState.ACTIVE_PROFILE_LOCKED
                self._active_profile_id = active['id']
            else:
                self._current_state = SystemState.PROFILE_SELECT
    
    @property
    def current_state(self) -> SystemState:
        return self._current_state
    
    @property
    def signup_step(self) -> SignUpStep:
        return self._signup_step
    
    @property
    def active_profile_id(self) -> Optional[int]:
        return self._active_profile_id
    
    @property
    def last_frame_info(self) -> Dict[str, Any]:
        return self._last_frame_info.copy()
    
    def register_callback(self, callback: Callable):
        """Register callback for state changes."""
        if callback not in self._state_callbacks:
            self._state_callbacks.append(callback)
    
    def _notify_state_change(self, old_state: SystemState, new_state: SystemState):
        """Notify all callbacks of state change."""
        for callback in self._state_callbacks:
            try:
                callback(old_state, new_state, self._last_frame_info)
            except Exception as e:
                print(f"State callback error: {e}")
    
    def _set_state(self, new_state: SystemState):
        """Set new state and notify callbacks."""
        if new_state != self._current_state:
            self._previous_state = self._current_state
            self._current_state = new_state
            self._notify_state_change(self._previous_state, new_state)
            print(f"State transition: {self._previous_state.value} → {new_state.value}")

    # ==================== STATE TRANSITION METHODS ====================

    def start_signup(self, profile_name: str = None) -> Dict[str, Any]:
        """Start the signup process for a new profile."""
        if self._current_state not in [SystemState.FIRST_RUN, SystemState.PROFILE_SELECT]:
            return {'success': False, 'error': 'Cannot start signup from current state'}

        self._signup_step = SignUpStep.ENTER_NAME if not profile_name else SignUpStep.POSITION_FACE
        self._set_state(SystemState.SIGN_UP)

        return {'success': True, 'step': self._signup_step.value}

    def set_signup_step(self, step: SignUpStep):
        """Update the current signup step."""
        if self._current_state == SystemState.SIGN_UP:
            self._signup_step = step

    def complete_signup(self, profile_id: int) -> Dict[str, Any]:
        """Complete signup and transition to locked state."""
        if self._current_state != SystemState.SIGN_UP:
            return {'success': False, 'error': 'Not in signup state'}

        # Verify profile has face enrolled
        if not self.profile_manager.is_face_enrolled(profile_id):
            return {'success': False, 'error': 'Face not enrolled for profile'}

        self._active_profile_id = profile_id
        self._signup_step = SignUpStep.COMPLETE
        self._set_state(SystemState.ACTIVE_PROFILE_LOCKED)

        return {'success': True, 'profile_id': profile_id}

    def cancel_signup(self) -> Dict[str, Any]:
        """Cancel signup and return to appropriate state."""
        if self._current_state != SystemState.SIGN_UP:
            return {'success': False, 'error': 'Not in signup state'}

        self._signup_step = SignUpStep.ENTER_NAME

        # Return to FIRST_RUN if no profiles, otherwise PROFILE_SELECT
        if self.profile_manager.get_profile_count() == 0:
            self._set_state(SystemState.FIRST_RUN)
        else:
            self._set_state(SystemState.PROFILE_SELECT)

        return {'success': True}

    def select_profile(self, profile_id: int) -> Dict[str, Any]:
        """Select and lock to a specific profile."""
        if self._current_state not in [SystemState.PROFILE_SELECT, SystemState.ACTIVE_PROFILE_LOCKED]:
            return {'success': False, 'error': 'Cannot select profile from current state'}

        profile = self.profile_manager.get_profile(profile_id)
        if not profile:
            return {'success': False, 'error': 'Profile not found'}

        if not self.profile_manager.is_face_enrolled(profile_id):
            return {'success': False, 'error': 'Profile has no face enrolled'}

        # Load face embedding into authenticator
        if self.face_authenticator:
            embedding_json = self.profile_manager.get_face_embedding(profile_id)
            self.face_authenticator.set_enrolled_embedding(embedding_json)
            self.face_authenticator.reset_auth_state()

        self._active_profile_id = profile_id
        self.profile_manager.switch_profile(profile_id)
        self._set_state(SystemState.ACTIVE_PROFILE_LOCKED)

        return {'success': True, 'profile': profile}

    def go_to_profile_select(self) -> Dict[str, Any]:
        """Return to profile selection screen."""
        if self.profile_manager.get_profile_count() == 0:
            self._set_state(SystemState.FIRST_RUN)
        else:
            self._set_state(SystemState.PROFILE_SELECT)
        return {'success': True}

    def reset_system(self) -> Dict[str, Any]:
        """Reset the entire system - clear all profiles and data."""
        self._set_state(SystemState.RESET)

        try:
            # Clear all profiles
            if self.profile_manager:
                self.profile_manager.reset_all_profiles()

            # Reset face authenticator
            if self.face_authenticator:
                self.face_authenticator.reset_auth_state()
                self.face_authenticator.enrolled_embedding = None

            # Reset state
            self._active_profile_id = None
            self._last_frame_info = {
                'faces_detected': 0,
                'matched_face': None,
                'match_similarity': 0.0,
                'face_bboxes': [],
                'matched_bbox': None,
                'message': '',
                'timestamp': 0
            }

            self._set_state(SystemState.FIRST_RUN)
            return {'success': True, 'message': 'System reset complete'}
        except Exception as e:
            return {'success': False, 'error': str(e)}

    # ==================== FRAME PROCESSING ====================

    def process_frame(self, frame, face_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process frame analysis results and determine if posture detection should proceed.

        Args:
            frame: The video frame (for reference)
            face_results: Results from FaceAuthenticator.analyze_frame()
                - faces_detected: int
                - matched_face: bool or None
                - match_similarity: float
                - face_bboxes: list of bounding boxes
                - matched_bbox: bounding box of matched face

        Returns:
            Dict with:
                - allow_posture: bool - whether to process posture
                - allow_logging: bool - whether to log posture data
                - message: str - status message
                - state: str - current state
        """
        self._last_frame_info = {
            **face_results,
            'timestamp': time.time()
        }

        faces_detected = face_results.get('faces_detected', 0)
        matched_face = face_results.get('matched_face', None)
        match_similarity = face_results.get('match_similarity', 0.0)

        result = {
            'allow_posture': False,
            'allow_logging': False,
            'message': '',
            'state': self._current_state.value,
            'matched_bbox': face_results.get('matched_bbox'),
            'face_bboxes': face_results.get('face_bboxes', [])
        }

        # Handle based on current state
        if self._current_state == SystemState.FIRST_RUN:
            result['message'] = 'Please create your first profile to begin'
            return result

        if self._current_state == SystemState.SIGN_UP:
            # During signup, require exactly one face
            if faces_detected == 0:
                result['message'] = 'Position your face in the camera'
            elif faces_detected > 1:
                result['message'] = 'Only one person allowed during signup'
            else:
                result['message'] = 'Face detected - hold steady'
                result['allow_posture'] = False  # Still no posture during signup
            return result

        if self._current_state == SystemState.PROFILE_SELECT:
            result['message'] = 'Please select a profile to continue'
            return result

        # ACTIVE_PROFILE_LOCKED, NO_MATCH_PAUSE, MULTI_PERSON_BLOCKED states
        if self._current_state in [SystemState.ACTIVE_PROFILE_LOCKED,
                                    SystemState.NO_MATCH_PAUSE,
                                    SystemState.MULTI_PERSON_BLOCKED]:

            # Check for multiple people
            if faces_detected > 1:
                # Check if exactly one matches
                if matched_face and match_similarity > 0:
                    # One match among multiple - this is okay
                    result['allow_posture'] = True
                    result['allow_logging'] = True
                    result['message'] = f'Verified (ignoring {faces_detected - 1} other person(s))'
                    self._set_state(SystemState.ACTIVE_PROFILE_LOCKED)
                else:
                    # Multiple people, none or ambiguous match
                    result['message'] = "Multiple people detected - can't measure posture"
                    self._set_state(SystemState.MULTI_PERSON_BLOCKED)
                return result

            # Single person or no one
            if faces_detected == 0:
                result['message'] = 'No face detected'
                self._set_state(SystemState.NO_MATCH_PAUSE)
                return result

            # Exactly one face
            if matched_face:
                result['allow_posture'] = True
                result['allow_logging'] = True
                result['message'] = f'Verified: {match_similarity:.0%} match'
                self._set_state(SystemState.ACTIVE_PROFILE_LOCKED)
            else:
                result['message'] = 'Face not recognized'
                self._set_state(SystemState.NO_MATCH_PAUSE)

            return result

        return result

    # ==================== STATUS METHODS ====================

    def get_status(self) -> Dict[str, Any]:
        """Get current system status for API/UI."""
        active_profile = None
        if self._active_profile_id and self.profile_manager:
            active_profile = self.profile_manager.get_profile(self._active_profile_id)

        return {
            'state': self._current_state.value,
            'previous_state': self._previous_state.value if self._previous_state else None,
            'signup_step': self._signup_step.value if self._current_state == SystemState.SIGN_UP else None,
            'active_profile': active_profile,
            'active_profile_id': self._active_profile_id,
            'last_frame_info': self._last_frame_info,
            'is_posture_allowed': self._current_state == SystemState.ACTIVE_PROFILE_LOCKED,
            'profile_count': self.profile_manager.get_profile_count() if self.profile_manager else 0
        }

    def is_posture_allowed(self) -> bool:
        """Check if posture detection should be active."""
        return self._current_state == SystemState.ACTIVE_PROFILE_LOCKED

    def is_logging_allowed(self) -> bool:
        """Check if posture data should be logged."""
        return (self._current_state == SystemState.ACTIVE_PROFILE_LOCKED and
                self._last_frame_info.get('matched_face', False))


# Singleton accessor
_state_manager_instance: Optional[SystemStateManager] = None

def get_system_state_manager(profile_manager=None, face_authenticator=None) -> SystemStateManager:
    """Get or create the singleton SystemStateManager instance."""
    global _state_manager_instance
    if _state_manager_instance is None:
        _state_manager_instance = SystemStateManager(profile_manager, face_authenticator)
    return _state_manager_instance

def reset_state_manager():
    """Reset the singleton instance (for testing)."""
    global _state_manager_instance
    SystemStateManager._instance = None
    _state_manager_instance = None

