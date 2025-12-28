"""
HTTP/WebSocket Server for Posture Detection System
Streams real-time posture data to mobile app via HTTP/WebSocket.
Works on both Windows (for testing) and Raspberry Pi.
"""
import os
import time
import json
import threading
import subprocess
from threading import Lock
from datetime import datetime
from collections import deque

# Try to import Flask and SocketIO
try:
    from flask import Flask, jsonify, render_template_string, Response, request
    from flask_socketio import SocketIO, emit
    from flask_cors import CORS
    HTTP_SERVER_AVAILABLE = True
except ImportError:
    HTTP_SERVER_AVAILABLE = False
    print("Warning: Flask/SocketIO not installed. Install with: pip install flask flask-socketio flask-cors")

# Import Profile Manager
try:
    from profile_manager import get_profile_manager, MAX_PROFILES
    PROFILE_MANAGER_AVAILABLE = True
except ImportError:
    PROFILE_MANAGER_AVAILABLE = False
    print("Warning: Profile manager not available.")

# Import Face Authenticator
FACE_AUTH_AVAILABLE = False
try:
    from face_authenticator import FaceAuthenticator, FACE_MESH_AVAILABLE, get_face_authenticator
    if FACE_MESH_AVAILABLE:
        FACE_AUTH_AVAILABLE = True
except ImportError:
    print("Warning: Face authenticator not available.")

# Import System State Manager
SYSTEM_STATE_AVAILABLE = False
try:
    from system_state_manager import (
        get_system_state_manager, SystemState, SignUpStep, reset_state_manager
    )
    SYSTEM_STATE_AVAILABLE = True
except ImportError:
    print("Warning: System state manager not available.")


class PostureHTTPServer:
    """
    HTTP/WebSocket server that streams posture detection data to mobile app.
    Works on both Windows and Raspberry Pi.
    """
    
    def __init__(self, port=5000, host='0.0.0.0'):
        """
        Initialize HTTP server.
        """
        if not HTTP_SERVER_AVAILABLE:
            raise RuntimeError("Flask not available. Install with: pip install flask flask-socketio flask-cors")
        
        self.port = port
        self.host = host
        self.app = Flask(__name__)
        self.app.config['SECRET_KEY'] = 'posture_monitor_secret_key'
        CORS(self.app)  # Enable CORS for mobile app
        self.socketio = SocketIO(self.app, cors_allowed_origins="*")
        
        # Thread safety for video streaming
        self.frame_lock = Lock()
        self.current_frame = None

        # Data storage
        self.latest_data = None
        self.session_summary = None
        self.health_report = None
        self.daily_report = None
        self.recovery_report = None
        self.disease_predictions = None
        self.realtime_data_history = deque(maxlen=100)

        # Profile Manager
        self.profile_manager = None
        if PROFILE_MANAGER_AVAILABLE:
            try:
                self.profile_manager = get_profile_manager()
                print("Profile Manager initialized successfully")
            except Exception as e:
                print(f"Failed to initialize Profile Manager: {e}")

        # Setup routes
        self._setup_routes()
        self._setup_socketio()
        self._setup_profile_routes()

        print(f"HTTP Server initialized on {host}:{port}")
    
    def _setup_routes(self):
        """Setup HTTP routes and SocketIO events that require app context."""
        
        @self.socketio.on('shutdown_device')
        def handle_shutdown():
            print("Received shutdown command from Dashboard...")
            
            # 1. SAVE THE DATA FIRST!
            if 'health_monitor' in globals() and health_monitor:
                try:
                    filename = health_monitor.save_session()
                    print(f"Session saved to {filename} before shutdown.")
                except Exception as e:
                    print(f"Error saving session: {e}")
                    
            # 2. Tell the UI we are shutting down
            emit('shutdown_response', {'status': 'shutting_down'}, broadcast=True)
            
            # 3. Actually shut down the Pi (Wait 2 seconds so the UI gets the message)
            import time
            time.sleep(2)
            
            # Execute Linux shutdown command
            os.system("sudo shutdown now")

        # --- WI-FI CONFIGURATION LOGIC ---
        @self.socketio.on('configure_wifi')
        def handle_wifi_config(data):
            ssid = data.get('ssid')
            password = data.get('password')
            print(f"Received Wi-Fi Config for: {ssid}")
            
            # Create a dummy file to tell detect.py we are busy
            with open('/tmp/wifi_configuring', 'w') as f:
                f.write('1')

            def connect_thread(ssid, password):
                time.sleep(2) # Give the LED time to start spinning
                print(f"Mesh-Safe Connect for: {ssid}")
                
                # 1. NUCLEAR CLEANUP
                subprocess.run(['sudo', 'nmcli', 'con', 'delete', ssid], capture_output=True)
                subprocess.run(['sudo', 'nmcli', 'con', 'delete', 'HomeWifi'], capture_output=True)
                
                # 2. CREATE ROAMING PROFILE
                subprocess.run(['sudo', 'nmcli', 'con', 'add', 'type', 'wifi', 'con-name', ssid, 'ssid', ssid], capture_output=True)

                # 3. FORCE SECURITY (WPA2)
                subprocess.run(['sudo', 'nmcli', 'con', 'modify', ssid, 'wifi-sec.key-mgmt', 'wpa-psk'], capture_output=True)
            
                # 4. SET PASSWORD
                subprocess.run(['sudo', 'nmcli', 'con', 'modify', ssid, 'wifi-sec.psk', password], capture_output=True)

                # 5. CONNECT
                print("Activating connection...")
                result = subprocess.run(['sudo', 'nmcli', 'con', 'up', ssid], capture_output=True, text=True)
                
                if result.returncode == 0:
                    print("SUCCESS! Connected.")
                    # Set Priority High
                    subprocess.run(['sudo', 'nmcli', 'connection', 'modify', ssid, 'connection.autoconnect-priority', '100'])
                else:
                    print(f"Failed. Error: {result.stderr}")
                    # If failed, remove flag so LED goes back to Error/Hotspot state
                    if os.path.exists('/tmp/wifi_configuring'):
                        os.remove('/tmp/wifi_configuring')

            # 1. Start the background worker
            t = threading.Thread(target=connect_thread, args=(ssid, password))
            t.start()
            
            # 2. Send confirmation to UI
            self.socketio.emit('wifi_response', {'success': True, 'message': 'Applying settings...'})
            
            return {'status': 'configuring', 'message': f'Connecting to {ssid}...'}

        # --- SERVE UI ---
        @self.app.route('/')
        def index():
            """Serve mobile web interface."""
            return render_template_string(HTML_INTERFACE)
        
        @self.app.route('/api/realtime', methods=['GET'])
        def get_realtime():
            if self.latest_data:
                return jsonify(self.latest_data)
            return jsonify({"status": "no_data"}), 404
        
        @self.app.route('/api/summary', methods=['GET'])
        def get_summary():
            if self.session_summary:
                return jsonify(self.session_summary)
            return jsonify({"status": "no_summary"}), 404
        
        @self.app.route('/api/report', methods=['GET'])
        def get_report():
            if self.health_report:
                return jsonify(self.health_report)
            return jsonify({"status": "no_report"}), 404
        
        @self.app.route('/api/history', methods=['GET'])
        def get_history():
            return jsonify(list(self.realtime_data_history))
        
        @self.app.route('/api/status', methods=['GET'])
        def get_status():
            return jsonify({
                "status": "running",
                "timestamp": time.time(),
                "has_data": self.latest_data is not None
            })
        
        @self.app.route('/api/daily', methods=['GET'])
        def get_daily():
            if self.daily_report:
                return jsonify(self.daily_report)
            return jsonify({"status": "no_daily_data"}), 404
        
        @self.app.route('/api/recovery', methods=['GET'])
        def get_recovery():
            if self.recovery_report:
                return jsonify(self.recovery_report)
            return jsonify({"status": "no_recovery_data"}), 404
        
        @self.app.route('/api/diseases', methods=['GET'])
        def get_diseases():
            if self.disease_predictions is not None:
                return jsonify(self.disease_predictions)
            return jsonify({"status": "no_disease_data"}), 404

        @self.app.route('/video_feed')
        def video_feed():
            return Response(self._generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

    def update_frame(self, frame_bytes):
        """Update the current video frame."""
        with self.frame_lock:
            self.current_frame = frame_bytes

    def _generate_frames(self):
        """Generator function for video streaming."""
        while True:
            with self.frame_lock:
                if self.current_frame is None:
                    time.sleep(0.1)
                    continue
                frame_data = self.current_frame

            # Yield the frame in MJPEG format
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_data + b'\r\n')
            time.sleep(0.03) # Cap at ~30 FPS to save bandwidth

    def _setup_socketio(self):
        """Setup WebSocket events."""
        
        @self.socketio.on('connect')
        def handle_connect():
            print(f"Client connected: {request.sid}")
            emit('status', {'message': 'Connected to Posture Monitor'})
            # Send all latest data immediately
            if self.latest_data: emit('realtime', self.latest_data)
            if self.session_summary: emit('summary', self.session_summary)
            if self.daily_report: emit('daily', self.daily_report)
            if self.recovery_report: emit('recovery', self.recovery_report)
            if self.disease_predictions: emit('diseases', self.disease_predictions)
        
        @self.socketio.on('disconnect')
        def handle_disconnect():
            print(f"Client disconnected: {request.sid}")
        
        # --- DATA REQUEST HANDLERS ---
        @self.socketio.on('request_realtime')
        def handle_realtime_request():
            if self.latest_data: emit('realtime', self.latest_data)
        
        @self.socketio.on('request_summary')
        def handle_summary_request():
            if self.session_summary: emit('summary', self.session_summary)
        
        @self.socketio.on('request_report')
        def handle_report_request():
            if self.health_report: emit('report', self.health_report)
        
        @self.socketio.on('request_daily')
        def handle_daily_request():
            # 1. Initialize Default Totals (Start at 0)
            total_time = 0.0
            total_correct = 0.0
            total_sessions = 0
            
            # 2. Add Saved Data from File (History)
            today = datetime.now().strftime('%Y%m%d')
            filename = f"daily_data_{today}.json"
            
            file_data = {} # Keep empty if file doesn't exist
            
            if os.path.exists(filename):
                try:
                    with open(filename, 'r') as f:
                        file_data = json.load(f)
                        
                    # Add file numbers to our totals
                    total_time += file_data.get('total_time_minutes', 0)
                    total_correct += file_data.get('total_correct_minutes', 0)
                    
                    if 'sessions' in file_data and isinstance(file_data['sessions'], list):
                        total_sessions += len(file_data['sessions'])
                        
                except Exception as e:
                    print(f"Error reading daily file: {e}")

            # 3. Add Live Data from Memory (Right Now)
            # We check 'self.session_summary' which updates every second
            if self.session_summary and 'data' in self.session_summary:
                live_data = self.session_summary['data']
                
                # Add live numbers to totals
                total_time += live_data.get('session_duration_minutes', 0)
                total_correct += live_data.get('correct_time_minutes', 0)
                total_sessions += 1 # Count the current session too!

            # 4. Calculate Final Score Percentage
            if total_time > 0:
                final_score = (total_correct / total_time) * 100
            else:
                final_score = 0

            # 5. Prepare the Combined Packet
            combined_data = {
                'date': file_data.get('date', datetime.now().strftime('%Y-%m-%d')),
                'total_sessions': total_sessions,
                'total_time_minutes': total_time,
                'total_correct_minutes': total_correct,
                'correct_percent': final_score,
                # Keep the old session list for reference if needed
                'sessions': file_data.get('sessions', []) 
            }

            # 6. Send to Dashboard
            emit('daily', {'type': 'daily', 'data': combined_data})
            print(f"Sent Combined Report: {total_sessions} Sessions, Score: {final_score:.1f}%")
        
        @self.socketio.on('request_recovery')
        def handle_recovery_request():
            # 1. Initialize Totals
            total_attempts = 0
            failed_attempts = 0
            
            # 2. Add Saved Data from File
            today = datetime.now().strftime('%Y%m%d')
            filename = f"daily_data_{today}.json"
            
            if os.path.exists(filename):
                try:
                    with open(filename, 'r') as f:
                        file_data = json.load(f)
                    total_attempts += file_data.get('total_recovery_attempts', 0)
                    failed_attempts += file_data.get('total_failed_recoveries', 0)
                except: pass

            # 3. Add Live Data
            if self.recovery_report and 'data' in self.recovery_report:
                live_data = self.recovery_report['data']
                total_attempts += live_data.get('total_attempts', 0)
                failed_attempts += live_data.get('failed_attempts', 0)

            # 4. Calculate Success Rate
            if total_attempts > 0:
                rate = ((total_attempts - failed_attempts) / total_attempts) * 100
            else:
                rate = 100

            # 5. Send Combined Data
            data = {
                'total_attempts': total_attempts,
                'success_rate': rate,
                # If we are currently IN recovery, show progress
                'recovery_progress': self.recovery_report['data'].get('recovery_progress') if (self.recovery_report and 'data' in self.recovery_report) else None
            }
            emit('recovery', {'type': 'recovery', 'data': data})
        
        @self.socketio.on('request_diseases')
        def handle_diseases_request():
            if self.disease_predictions:
                emit('diseases', self.disease_predictions)
            else:
                emit('diseases', {'type': 'diseases', 'data': []})

    def _setup_profile_routes(self):
        """Setup profile management HTTP routes and WebSocket events."""
        if not self.profile_manager:
            print("Profile manager not available, skipping profile routes")
            return

        # --- HTTP REST API ROUTES ---
        @self.app.route('/api/profiles', methods=['GET'])
        def get_profiles():
            """Get all profiles with active profile indicator."""
            try:
                profiles = self.profile_manager.get_all_profiles()
                active = self.profile_manager.get_active_profile()
                return jsonify({
                    'profiles': profiles,
                    'active_profile_id': active['id'] if active else None,
                    'max_profiles': MAX_PROFILES,
                    'can_create': self.profile_manager.can_create_profile()
                })
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/profiles', methods=['POST'])
        def create_profile():
            """Create a new profile."""
            try:
                data = request.get_json()
                name = data.get('name', '').strip()
                settings = data.get('settings')
                profile = self.profile_manager.create_profile(name, settings)
                self.socketio.emit('profiles_updated', {'action': 'created', 'profile': profile})
                return jsonify(profile), 201
            except ValueError as e:
                return jsonify({'error': str(e)}), 400
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/profiles/<int:profile_id>', methods=['GET'])
        def get_profile(profile_id):
            """Get a specific profile."""
            profile = self.profile_manager.get_profile(profile_id)
            if profile:
                return jsonify(profile)
            return jsonify({'error': 'Profile not found'}), 404

        @self.app.route('/api/profiles/<int:profile_id>', methods=['PUT'])
        def update_profile(profile_id):
            """Update a profile's name and/or settings."""
            try:
                data = request.get_json()
                name = data.get('name')
                settings = data.get('settings')
                profile = self.profile_manager.update_profile(profile_id, name, settings)
                self.socketio.emit('profiles_updated', {'action': 'updated', 'profile': profile})
                return jsonify(profile)
            except ValueError as e:
                return jsonify({'error': str(e)}), 400
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/profiles/<int:profile_id>', methods=['DELETE'])
        def delete_profile(profile_id):
            """Delete a profile."""
            try:
                deleted = self.profile_manager.delete_profile(profile_id)
                if deleted:
                    self.socketio.emit('profiles_updated', {'action': 'deleted', 'profile_id': profile_id})
                    return jsonify({'success': True})
                return jsonify({'error': 'Profile not found'}), 404
            except ValueError as e:
                return jsonify({'error': str(e)}), 400
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/profiles/<int:profile_id>/activate', methods=['POST'])
        def activate_profile(profile_id):
            """Switch to a different profile."""
            try:
                profile = self.profile_manager.switch_profile(profile_id)
                self.socketio.emit('profile_switched', {'profile': profile})
                return jsonify(profile)
            except ValueError as e:
                return jsonify({'error': str(e)}), 400
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/profiles/active', methods=['GET'])
        def get_active_profile():
            """Get the currently active profile."""
            active = self.profile_manager.get_active_profile()
            if active:
                return jsonify(active)
            return jsonify({'error': 'No active profile'}), 404

        # --- WEBSOCKET EVENTS ---
        @self.socketio.on('request_profiles')
        def handle_profiles_request():
            """Send all profiles to client."""
            try:
                profiles = self.profile_manager.get_all_profiles()
                active = self.profile_manager.get_active_profile()
                emit('profiles', {
                    'profiles': profiles,
                    'active_profile_id': active['id'] if active else None,
                    'max_profiles': MAX_PROFILES,
                    'can_create': self.profile_manager.can_create_profile()
                })
            except Exception as e:
                emit('profiles_error', {'error': str(e)})

        @self.socketio.on('create_profile')
        def handle_create_profile(data):
            """Create a new profile via WebSocket."""
            try:
                name = data.get('name', '').strip()
                settings = data.get('settings')
                profile = self.profile_manager.create_profile(name, settings)
                emit('profile_created', {'success': True, 'profile': profile}, broadcast=True)
            except ValueError as e:
                emit('profile_created', {'success': False, 'error': str(e)})
            except Exception as e:
                emit('profile_created', {'success': False, 'error': str(e)})

        @self.socketio.on('update_profile')
        def handle_update_profile(data):
            """Update a profile via WebSocket."""
            try:
                profile_id = data.get('id')
                name = data.get('name')
                settings = data.get('settings')
                profile = self.profile_manager.update_profile(profile_id, name, settings)
                emit('profile_updated', {'success': True, 'profile': profile}, broadcast=True)
            except ValueError as e:
                emit('profile_updated', {'success': False, 'error': str(e)})
            except Exception as e:
                emit('profile_updated', {'success': False, 'error': str(e)})

        @self.socketio.on('delete_profile')
        def handle_delete_profile(data):
            """Delete a profile via WebSocket."""
            try:
                profile_id = data.get('id')
                deleted = self.profile_manager.delete_profile(profile_id)
                emit('profile_deleted', {'success': deleted, 'profile_id': profile_id}, broadcast=True)
            except ValueError as e:
                emit('profile_deleted', {'success': False, 'error': str(e)})
            except Exception as e:
                emit('profile_deleted', {'success': False, 'error': str(e)})

        @self.socketio.on('switch_profile')
        def handle_switch_profile(data):
            """Switch to a different profile via WebSocket."""
            try:
                profile_id = data.get('id')
                profile = self.profile_manager.switch_profile(profile_id)
                emit('profile_switched', {'success': True, 'profile': profile}, broadcast=True)
            except ValueError as e:
                emit('profile_switched', {'success': False, 'error': str(e)})
            except Exception as e:
                emit('profile_switched', {'success': False, 'error': str(e)})

        # --- FACE ENROLLMENT ROUTES ---
        @self.app.route('/api/profiles/<int:profile_id>/face', methods=['POST'])
        def enroll_face(profile_id):
            """Enroll face embedding for a profile."""
            try:
                data = request.get_json()
                embedding_json = data.get('embedding')
                if not embedding_json:
                    return jsonify({'error': 'No face embedding provided'}), 400

                success = self.profile_manager.save_face_embedding(profile_id, embedding_json)
                if success:
                    self.socketio.emit('face_enrolled', {
                        'profile_id': profile_id,
                        'has_face_enrollment': True
                    })
                    return jsonify({'success': True, 'message': 'Face enrolled successfully'})
                return jsonify({'error': 'Profile not found'}), 404
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/profiles/<int:profile_id>/face', methods=['DELETE'])
        def clear_face(profile_id):
            """Clear face enrollment for a profile."""
            try:
                success = self.profile_manager.clear_face_embedding(profile_id)
                if success:
                    self.socketio.emit('face_enrolled', {
                        'profile_id': profile_id,
                        'has_face_enrollment': False
                    })
                    return jsonify({'success': True, 'message': 'Face enrollment cleared'})
                return jsonify({'error': 'Profile not found'}), 404
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/profiles/<int:profile_id>/face/status', methods=['GET'])
        def face_status(profile_id):
            """Get face enrollment status for a profile."""
            try:
                is_enrolled = self.profile_manager.is_face_enrolled(profile_id)
                return jsonify({
                    'profile_id': profile_id,
                    'has_face_enrollment': is_enrolled
                })
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/profiles/<int:profile_id>/face/enroll', methods=['POST'])
        def enroll_face_from_image(profile_id):
            """Process image and enroll face for a profile."""
            if not FACE_AUTH_AVAILABLE:
                return jsonify({'error': 'Face authentication not available'}), 503

            try:
                import cv2
                import numpy as np
                import base64

                data = request.get_json()
                image_data = data.get('image')

                if not image_data:
                    return jsonify({'error': 'No image provided'}), 400

                # Decode base64 image
                if ',' in image_data:
                    image_data = image_data.split(',')[1]

                image_bytes = base64.b64decode(image_data)
                nparr = np.frombuffer(image_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if frame is None:
                    return jsonify({'error': 'Invalid image data'}), 400

                # Create face authenticator and extract embedding
                face_auth = FaceAuthenticator()
                success, embedding, message = face_auth.enroll_face(frame)

                if not success:
                    return jsonify({'success': False, 'error': message}), 400

                # Convert embedding to JSON and save
                embedding_json = FaceAuthenticator.embedding_to_json(embedding)
                saved = self.profile_manager.save_face_embedding(profile_id, embedding_json)

                if saved:
                    self.socketio.emit('face_enrolled', {
                        'profile_id': profile_id,
                        'has_face_enrollment': True
                    })
                    return jsonify({'success': True, 'message': 'Face enrolled successfully'})
                else:
                    return jsonify({'error': 'Failed to save embedding'}), 500

            except Exception as e:
                import traceback
                traceback.print_exc()
                return jsonify({'error': str(e)}), 500

        @self.socketio.on('enroll_face')
        def handle_enroll_face(data):
            """Enroll face via WebSocket."""
            try:
                profile_id = data.get('profile_id')
                embedding_json = data.get('embedding')
                if not embedding_json:
                    emit('face_enroll_result', {'success': False, 'error': 'No embedding provided'})
                    return

                success = self.profile_manager.save_face_embedding(profile_id, embedding_json)
                emit('face_enroll_result', {
                    'success': success,
                    'profile_id': profile_id,
                    'message': 'Face enrolled successfully' if success else 'Failed to enroll face'
                }, broadcast=True)
            except Exception as e:
                emit('face_enroll_result', {'success': False, 'error': str(e)})

        @self.socketio.on('clear_face')
        def handle_clear_face(data):
            """Clear face enrollment via WebSocket."""
            try:
                profile_id = data.get('profile_id')
                success = self.profile_manager.clear_face_embedding(profile_id)
                emit('face_cleared', {
                    'success': success,
                    'profile_id': profile_id
                }, broadcast=True)
            except Exception as e:
                emit('face_cleared', {'success': False, 'error': str(e)})

        # --- SYSTEM STATE MANAGEMENT ROUTES ---
        @self.app.route('/api/system/state', methods=['GET'])
        def get_system_state():
            """Get current system state."""
            if not SYSTEM_STATE_AVAILABLE:
                return jsonify({'error': 'System state manager not available'}), 503
            try:
                state_manager = get_system_state_manager()
                return jsonify(state_manager.get_status())
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/system/first-run', methods=['GET'])
        def check_first_run():
            """Check if this is first run (no complete profiles)."""
            try:
                is_first_run = self.profile_manager.get_profile_count() == 0
                has_complete = self.profile_manager.has_any_complete_profile() if hasattr(self.profile_manager, 'has_any_complete_profile') else not is_first_run
                return jsonify({
                    'is_first_run': is_first_run,
                    'has_complete_profile': has_complete,
                    'profile_count': self.profile_manager.get_profile_count()
                })
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/system/signup/start', methods=['POST'])
        def start_signup():
            """Start the signup process for a new profile."""
            if not SYSTEM_STATE_AVAILABLE:
                return jsonify({'error': 'System state manager not available'}), 503
            try:
                data = request.get_json() or {}
                profile_name = data.get('name')

                state_manager = get_system_state_manager()
                result = state_manager.start_signup(profile_name)

                if result['success']:
                    self.socketio.emit('system_state_changed', state_manager.get_status())

                return jsonify(result)
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/system/signup/complete', methods=['POST'])
        def complete_signup():
            """Complete signup after face enrollment."""
            if not SYSTEM_STATE_AVAILABLE:
                return jsonify({'error': 'System state manager not available'}), 503
            try:
                data = request.get_json()
                profile_id = data.get('profile_id')

                state_manager = get_system_state_manager()
                result = state_manager.complete_signup(profile_id)

                if result['success']:
                    self.socketio.emit('system_state_changed', state_manager.get_status())

                return jsonify(result)
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/system/signup/cancel', methods=['POST'])
        def cancel_signup():
            """Cancel signup process."""
            if not SYSTEM_STATE_AVAILABLE:
                return jsonify({'error': 'System state manager not available'}), 503
            try:
                state_manager = get_system_state_manager()
                result = state_manager.cancel_signup()

                if result['success']:
                    self.socketio.emit('system_state_changed', state_manager.get_status())

                return jsonify(result)
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/system/select-profile/<int:profile_id>', methods=['POST'])
        def select_profile_for_lock(profile_id):
            """Select a profile to lock the system to."""
            if not SYSTEM_STATE_AVAILABLE:
                return jsonify({'error': 'System state manager not available'}), 503
            try:
                state_manager = get_system_state_manager()
                result = state_manager.select_profile(profile_id)

                if result['success']:
                    self.socketio.emit('system_state_changed', state_manager.get_status())

                return jsonify(result)
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/system/reset', methods=['POST'])
        def reset_system():
            """Reset the entire system - delete all profiles."""
            if not SYSTEM_STATE_AVAILABLE:
                return jsonify({'error': 'System state manager not available'}), 503
            try:
                data = request.get_json() or {}
                confirm = data.get('confirm', False)

                if not confirm:
                    return jsonify({'error': 'Must confirm reset with confirm=true'}), 400

                state_manager = get_system_state_manager()
                result = state_manager.reset_system()

                if result['success']:
                    self.socketio.emit('system_reset', {'success': True})
                    self.socketio.emit('system_state_changed', state_manager.get_status())

                return jsonify(result)
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.socketio.on('get_system_state')
        def handle_get_system_state():
            """Get system state via WebSocket."""
            if SYSTEM_STATE_AVAILABLE:
                state_manager = get_system_state_manager()
                emit('system_state', state_manager.get_status())
            else:
                emit('system_state', {'error': 'Not available'})

        @self.socketio.on('select_profile')
        def handle_select_profile(data):
            """Select profile for system lock via WebSocket."""
            if not SYSTEM_STATE_AVAILABLE:
                emit('profile_selected', {'success': False, 'error': 'Not available'})
                return
            try:
                profile_id = data.get('profile_id')
                state_manager = get_system_state_manager()
                result = state_manager.select_profile(profile_id)
                emit('profile_selected', result, broadcast=True)
                if result['success']:
                    emit('system_state_changed', state_manager.get_status(), broadcast=True)
            except Exception as e:
                emit('profile_selected', {'success': False, 'error': str(e)})

    def start_server(self, debug=False):
        """Start HTTP server."""
        print(f"\n{'='*60}")
        print("Posture Detection HTTP Server")
        print(f"{'='*60}")
        print(f"Server running on: http://{self.host}:{self.port}")
        self.socketio.run(self.app, host=self.host, port=self.port, debug=debug, allow_unsafe_werkzeug=True, use_reloader=False)
    
    # --- UPDATE METHODS ---
    def update_realtime_data(self, posture_data):
        data = {"type": "realtime", "timestamp": time.time(), "data": posture_data}
        self.latest_data = data
        self.realtime_data_history.append(data)
        self.socketio.emit('realtime', data)
    
    def update_summary(self, summary):
        self.session_summary = {"type": "summary", "timestamp": time.time(), "data": summary}
        self.socketio.emit('summary', self.session_summary)
    
    def update_health_report(self, report):
        self.health_report = {"type": "report", "timestamp": time.time(), "data": report}
        self.socketio.emit('report', self.health_report)
    
    def update_daily_report(self, daily_report):
        self.daily_report = {"type": "daily", "timestamp": time.time(), "data": daily_report}
        self.socketio.emit('daily', self.daily_report)
    
    def update_recovery_report(self, recovery_report):
        self.recovery_report = {"type": "recovery", "timestamp": time.time(), "data": recovery_report}
        self.socketio.emit('recovery', self.recovery_report)
    
    def update_disease_predictions(self, diseases):
        self.disease_predictions = {"type": "diseases", "timestamp": time.time(), "data": diseases}
        self.socketio.emit('diseases', self.disease_predictions)
    
    def send_notification(self, message, level="info"):
        notification = {"type": "notification", "timestamp": time.time(), "level": level, "message": message}
        self.socketio.emit('notification', notification)


# Load HTML Interface
try:
    with open('modern_ui.html', 'r', encoding='utf-8') as f:
        HTML_INTERFACE = f.read()
except FileNotFoundError:
    HTML_INTERFACE = "<h1>Error: modern_ui.html not found</h1>"


def create_http_server(port=5000, host='0.0.0.0'):
    if not HTTP_SERVER_AVAILABLE:
        print("HTTP server not available.")
        return None
    try:
        return PostureHTTPServer(port=port, host=host)
    except Exception as e:
        print(f"Failed to create HTTP server: {e}")
        return None

if __name__ == "__main__":
    print("Starting HTTP server test...")
    server = create_http_server(port=5000)
    if server:
        server.start_server(debug=True)