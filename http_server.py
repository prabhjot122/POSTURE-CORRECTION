"""
HTTP/WebSocket Server for Posture Detection System
Streams real-time posture data to mobile app via HTTP/WebSocket.
Works on both Windows (for testing) and Raspberry Pi.

Installation:
    pip install flask flask-socketio flask-cors

Usage:
    python http_server.py
    Then open http://YOUR_IP:5000 in mobile browser or app
"""

import json
import time
import threading
from datetime import datetime
from collections import deque

# Try to import Flask and SocketIO
try:
    from flask import Flask, jsonify, render_template_string
    from flask_socketio import SocketIO, emit
    from flask_cors import CORS
    HTTP_SERVER_AVAILABLE = True
except ImportError:
    HTTP_SERVER_AVAILABLE = False
    print("Warning: Flask not installed. Install with: pip install flask flask-socketio flask-cors")


class PostureHTTPServer:
    """
    HTTP/WebSocket server that streams posture detection data to mobile app.
    Works on both Windows and Raspberry Pi.
    """
    
    def __init__(self, port=5000, host='0.0.0.0'):
        """
        Initialize HTTP server.
        
        Args:
            port: HTTP port (default: 5000)
            host: Host address (default: '0.0.0.0' for all interfaces)
        """
        if not HTTP_SERVER_AVAILABLE:
            raise RuntimeError("Flask not available. Install with: pip install flask flask-socketio flask-cors")
        
        self.port = port
        self.host = host
        self.app = Flask(__name__)
        self.app.config['SECRET_KEY'] = 'posture_monitor_secret_key'
        CORS(self.app)  # Enable CORS for mobile app
        self.socketio = SocketIO(self.app, cors_allowed_origins="*")
        
        # Data storage
        self.latest_data = None
        self.session_summary = None
        self.health_report = None
        self.realtime_data_history = deque(maxlen=100)
        
        # Setup routes
        self._setup_routes()
        self._setup_socketio()
        
        print(f"HTTP Server initialized on {host}:{port}")
    
    def _setup_routes(self):
        """Setup HTTP routes."""
        
        @self.app.route('/')
        def index():
            """Serve mobile web interface."""
            return render_template_string(HTML_INTERFACE)
        
        @self.app.route('/api/realtime', methods=['GET'])
        def get_realtime():
            """Get latest real-time data."""
            if self.latest_data:
                return jsonify(self.latest_data)
            return jsonify({"status": "no_data"}), 404
        
        @self.app.route('/api/summary', methods=['GET'])
        def get_summary():
            """Get session summary."""
            if self.session_summary:
                return jsonify(self.session_summary)
            return jsonify({"status": "no_summary"}), 404
        
        @self.app.route('/api/report', methods=['GET'])
        def get_report():
            """Get full health report."""
            if self.health_report:
                return jsonify(self.health_report)
            return jsonify({"status": "no_report"}), 404
        
        @self.app.route('/api/history', methods=['GET'])
        def get_history():
            """Get recent data history."""
            return jsonify(list(self.realtime_data_history))
        
        @self.app.route('/api/status', methods=['GET'])
        def get_status():
            """Get server status."""
            return jsonify({
                "status": "running",
                "timestamp": time.time(),
                "has_data": self.latest_data is not None,
                "has_summary": self.session_summary is not None,
                "has_report": self.health_report is not None
            })
        
        @self.app.route('/api/daily', methods=['GET'])
        def get_daily():
            """Get today's daily report."""
            daily_report = getattr(self, 'daily_report', None)
            if daily_report:
                return jsonify(daily_report)
            return jsonify({"status": "no_daily_data"}), 404
        
        @self.app.route('/api/recovery', methods=['GET'])
        def get_recovery():
            """Get recovery report."""
            recovery_report = getattr(self, 'recovery_report', None)
            if recovery_report:
                return jsonify(recovery_report)
            return jsonify({"status": "no_recovery_data"}), 404
        
        @self.app.route('/api/diseases', methods=['GET'])
        def get_diseases():
            """Get disease predictions."""
            diseases = getattr(self, 'disease_predictions', None)
            if diseases is not None:
                return jsonify(diseases)
            return jsonify({"status": "no_disease_data"}), 404
    
    def _setup_socketio(self):
        """Setup WebSocket events."""
        
        @self.socketio.on('connect')
        def handle_connect():
            """Handle client connection."""
            from flask import request
            print(f"Client connected: {request.sid}")
            emit('status', {'message': 'Connected to Posture Monitor'})
            # Send latest data immediately
            if self.latest_data:
                emit('realtime', self.latest_data)
            # Send all available reports immediately
            if hasattr(self, 'session_summary') and self.session_summary:
                emit('summary', self.session_summary)
            if hasattr(self, 'daily_report') and self.daily_report:
                emit('daily', self.daily_report)
            if hasattr(self, 'recovery_report') and self.recovery_report:
                emit('recovery', self.recovery_report)
            if hasattr(self, 'disease_predictions') and self.disease_predictions:
                emit('diseases', self.disease_predictions)
        
        @self.socketio.on('disconnect')
        def handle_disconnect():
            """Handle client disconnection."""
            from flask import request
            print(f"Client disconnected: {request.sid}")
        
        @self.socketio.on('request_realtime')
        def handle_realtime_request():
            """Handle real-time data request."""
            if self.latest_data:
                emit('realtime', self.latest_data)
        
        @self.socketio.on('request_summary')
        def handle_summary_request():
            """Handle summary request."""
            if self.session_summary:
                emit('summary', self.session_summary)
        
        @self.socketio.on('request_report')
        def handle_report_request():
            """Handle report request."""
            if self.health_report:
                emit('report', self.health_report)
        
        @self.socketio.on('request_daily')
        def handle_daily_request():
            """Handle daily report request."""
            daily_report = getattr(self, 'daily_report', None)
            if daily_report:
                emit('daily', daily_report)
            else:
                # Send default empty report
                from datetime import datetime
                emit('daily', {
                    'type': 'daily',
                    'timestamp': time.time(),
                    'data': {
                        'date': datetime.now().strftime('%Y-%m-%d'),
                        'total_sessions': 0,
                        'total_time_minutes': 0,
                        'total_correct_minutes': 0,
                        'total_wrong_minutes': 0,
                        'correct_percent': 0,
                        'total_alarms': 0,
                        'total_recovery_attempts': 0,
                        'total_failed_recoveries': 0,
                        'sessions': []
                    }
                })
        
        @self.socketio.on('request_recovery')
        def handle_recovery_request():
            """Handle recovery report request."""
            recovery_report = getattr(self, 'recovery_report', None)
            if recovery_report:
                emit('recovery', recovery_report)
            else:
                # Send default empty report
                emit('recovery', {
                    'type': 'recovery',
                    'timestamp': time.time(),
                    'data': {
                        'total_attempts': 0,
                        'failed_attempts': 0,
                        'successful_attempts': 0,
                        'success_rate': 100.0,
                        'current_state': 'NORMAL',
                        'recovery_attempts': [],
                        'right_slots_in_recovery': 0,
                        'recovery_progress': None
                    }
                })
        
        @self.socketio.on('request_diseases')
        def handle_diseases_request():
            """Handle disease predictions request."""
            diseases = getattr(self, 'disease_predictions', None)
            if diseases is not None:
                emit('diseases', diseases)
            else:
                # Send empty list
                emit('diseases', {
                    'type': 'diseases',
                    'timestamp': time.time(),
                    'data': []
                })
    
    def start_server(self, debug=False):
        """Start HTTP server."""
        print(f"\n{'='*60}")
        print("Posture Detection HTTP Server")
        print(f"{'='*60}")
        print(f"Server running on: http://{self.host}:{self.port}")
        print(f"Web interface: http://localhost:{self.port}")
        print(f"API endpoint: http://localhost:{self.port}/api/realtime")
        print(f"WebSocket: ws://localhost:{self.port}")
        print(f"\nTo access from phone:")
        print(f"1. Find your computer's IP address")
        print(f"2. Open http://YOUR_IP:{self.port} in phone browser")
        print(f"{'='*60}\n")
        
        self.socketio.run(self.app, host=self.host, port=self.port, debug=debug, allow_unsafe_werkzeug=True)
    
    def update_realtime_data(self, posture_data):
        """Update real-time posture data."""
        data = {
            "type": "realtime",
            "timestamp": time.time(),
            "data": posture_data
        }
        
        self.latest_data = data
        self.realtime_data_history.append(data)
        
        # Broadcast to all connected WebSocket clients
        self.socketio.emit('realtime', data)
    
    def update_summary(self, summary):
        """Update session summary."""
        self.session_summary = {
            "type": "summary",
            "timestamp": time.time(),
            "data": summary
        }
        self.socketio.emit('summary', self.session_summary)
    
    def update_health_report(self, report):
        """Update full health report."""
        self.health_report = {
            "type": "report",
            "timestamp": time.time(),
            "data": report
        }
        self.socketio.emit('report', self.health_report)
    
    def update_daily_report(self, daily_report):
        """Update daily report."""
        self.daily_report = {
            "type": "daily",
            "timestamp": time.time(),
            "data": daily_report
        }
        self.socketio.emit('daily', self.daily_report)
    
    def update_recovery_report(self, recovery_report):
        """Update recovery report."""
        self.recovery_report = {
            "type": "recovery",
            "timestamp": time.time(),
            "data": recovery_report
        }
        self.socketio.emit('recovery', self.recovery_report)
    
    def update_disease_predictions(self, diseases):
        """Update disease predictions."""
        self.disease_predictions = {
            "type": "diseases",
            "timestamp": time.time(),
            "data": diseases
        }
        self.socketio.emit('diseases', self.disease_predictions)
    
    def send_notification(self, message, level="info"):
        """Send notification to all clients."""
        notification = {
            "type": "notification",
            "timestamp": time.time(),
            "level": level,
            "message": message
        }
        self.socketio.emit('notification', notification)


# HTML Mobile Interface - Load from external file or use inline
try:
    with open('modern_ui.html', 'r', encoding='utf-8') as f:
        HTML_INTERFACE = f.read()
except FileNotFoundError:
    # Fallback to inline HTML if file not found
    HTML_INTERFACE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <title>Posture Monitor</title>
    <script src="https://cdn.socket.io/4.5.4/socket.io.min.js"></script>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: #fff;
            padding: 10px;
            min-height: 100vh;
        }
        .container {
            max-width: 500px;
            margin: 0 auto;
        }
        .header {
            text-align: center;
            padding: 20px;
            background: rgba(255,255,255,0.1);
            border-radius: 15px;
            margin-bottom: 20px;
        }
        .status-card {
            background: rgba(255,255,255,0.15);
            backdrop-filter: blur(10px);
            border-radius: 15px;
            padding: 20px;
            margin-bottom: 15px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        }
        .posture-display {
            font-size: 48px;
            font-weight: bold;
            text-align: center;
            margin: 20px 0;
        }
        .correct { color: #4ade80; }
        .wrong { color: #f87171; }
        .confidence-bar {
            width: 100%;
            height: 30px;
            background: rgba(255,255,255,0.2);
            border-radius: 15px;
            overflow: hidden;
            margin: 10px 0;
        }
        .confidence-fill {
            height: 100%;
            background: linear-gradient(90deg, #4ade80, #22c55e);
            transition: width 0.3s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: bold;
        }
        .info-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin-top: 15px;
        }
        .info-item {
            background: rgba(255,255,255,0.1);
            padding: 10px;
            border-radius: 10px;
            text-align: center;
        }
        .info-label {
            font-size: 12px;
            opacity: 0.8;
            margin-bottom: 5px;
        }
        .info-value {
            font-size: 20px;
            font-weight: bold;
        }
        .alarm-banner {
            background: #ef4444;
            padding: 15px;
            border-radius: 10px;
            margin: 10px 0;
            text-align: center;
            animation: pulse 2s infinite;
        }
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.7; }
        }
        .button {
            background: rgba(255,255,255,0.2);
            border: none;
            color: white;
            padding: 12px 24px;
            border-radius: 10px;
            font-size: 16px;
            cursor: pointer;
            width: 100%;
            margin: 5px 0;
            transition: background 0.3s;
        }
        .button:hover {
            background: rgba(255,255,255,0.3);
        }
        .connection-status {
            position: fixed;
            top: 10px;
            right: 10px;
            padding: 5px 10px;
            border-radius: 20px;
            font-size: 12px;
        }
        .connected { background: #4ade80; }
        .disconnected { background: #f87171; }
    </style>
</head>
<body>
    <div class="container">
        <div class="connection-status" id="connectionStatus">
            <span id="statusText">Connecting...</span>
        </div>
        
        <div class="header">
            <h1>📱 Posture Monitor</h1>
            <p>Real-time Posture Detection</p>
        </div>
        
        <div class="status-card">
            <div class="posture-display" id="postureDisplay">
                Waiting...
            </div>
            <div class="confidence-bar">
                <div class="confidence-fill" id="confidenceBar" style="width: 0%">
                    0%
                </div>
            </div>
            <div id="postureDescription" style="text-align: center; margin-top: 10px; opacity: 0.9;">
                No data received
            </div>
        </div>
        
        <div class="status-card" id="slotInfo" style="display: none;">
            <h3 style="margin-bottom: 10px;">10-Second Slot</h3>
            <div class="info-grid">
                <div class="info-item">
                    <div class="info-label">Slot Type</div>
                    <div class="info-value" id="slotType">-</div>
                </div>
                <div class="info-item">
                    <div class="info-label">Time Remaining</div>
                    <div class="info-value" id="slotRemaining">-</div>
                </div>
            </div>
        </div>
        
        <div class="status-card" id="alarmInfo" style="display: none;">
            <h3 style="margin-bottom: 10px;">⚠️ Alarm Status</h3>
            <div id="alarmContent"></div>
        </div>
        
        <div class="status-card">
            <h3 style="margin-bottom: 10px;">Session Summary</h3>
            <div class="info-grid" id="summaryGrid">
                <div class="info-item">
                    <div class="info-label">Duration</div>
                    <div class="info-value" id="duration">0m</div>
                </div>
                <div class="info-item">
                    <div class="info-label">Correct %</div>
                    <div class="info-value" id="correctPercent">0%</div>
                </div>
                <div class="info-item">
                    <div class="info-label">Alarms</div>
                    <div class="info-value" id="alarms">0</div>
                </div>
                <div class="info-item">
                    <div class="info-label">State</div>
                    <div class="info-value" id="state">NORMAL</div>
                </div>
            </div>
        </div>
        
        <button class="button" onclick="requestSummary()">Refresh Summary</button>
        <button class="button" onclick="requestReport()">Get Full Report</button>
    </div>
    
    <script>
        const socket = io();
        let latestData = null;
        
        socket.on('connect', () => {
            updateConnectionStatus(true);
            socket.emit('request_realtime');
        });
        
        socket.on('disconnect', () => {
            updateConnectionStatus(false);
        });
        
        socket.on('realtime', (data) => {
            latestData = data;
            updateDisplay(data);
        });
        
        socket.on('summary', (data) => {
            updateSummary(data.data);
        });
        
        socket.on('report', (data) => {
            alert('Full report received! Check console for details.');
            console.log('Full Report:', data);
        });
        
        socket.on('notification', (notification) => {
            showNotification(notification.message, notification.level);
        });
        
        function updateConnectionStatus(connected) {
            const status = document.getElementById('connectionStatus');
            const text = document.getElementById('statusText');
            if (connected) {
                status.className = 'connection-status connected';
                text.textContent = 'Connected';
            } else {
                status.className = 'connection-status disconnected';
                text.textContent = 'Disconnected';
            }
        }
        
        function updateDisplay(data) {
            if (!data || !data.data) return;
            
            const d = data.data;
            const postureEl = document.getElementById('postureDisplay');
            const descEl = document.getElementById('postureDescription');
            const confBar = document.getElementById('confidenceBar');
            
            // Update posture
            postureEl.textContent = d.posture_class || 'Unknown';
            postureEl.className = d.is_correct ? 'posture-display correct' : 'posture-display wrong';
            
            // Update confidence
            const confidence = (d.confidence * 100).toFixed(1);
            confBar.style.width = confidence + '%';
            confBar.textContent = confidence + '%';
            
            // Update description
            const descriptions = {
                'R1': 'Upright Neutral',
                'R2': 'Slight Recline',
                'R3': 'Slight Forward Tilt',
                'W1': 'Thoracic Hunch',
                'W2': 'Forward Head',
                'W3': 'Deep Forward Lean',
                'W11': 'Head Tilt'
            };
            descEl.textContent = descriptions[d.posture_class] || d.posture_class;
            
            // Update slot info
            if (d.slot_info) {
                document.getElementById('slotInfo').style.display = 'block';
                document.getElementById('slotType').textContent = d.slot_info.type.toUpperCase();
                document.getElementById('slotRemaining').textContent = Math.ceil(d.slot_info.remaining) + 's';
            }
            
            // Update alarm info
            if (d.alarm_info) {
                const alarmEl = document.getElementById('alarmInfo');
                const alarmContent = document.getElementById('alarmContent');
                
                if (d.alarm_info.active) {
                    alarmEl.style.display = 'block';
                    const level = d.alarm_info.level === 2 ? 'HARD' : 'SOFT';
                    alarmContent.innerHTML = `
                        <div class="alarm-banner">
                            <strong>${level} ALARM</strong><br>
                            State: ${d.alarm_info.state}<br>
                            Wrong Slots: ${d.alarm_info.wrong_slots_2min}/12
                        </div>
                    `;
                } else {
                    alarmEl.style.display = 'none';
                }
                
                // Update state
                document.getElementById('state').textContent = d.alarm_info.state;
            }
        }
        
        function updateSummary(summary) {
            if (!summary) return;
            
            document.getElementById('duration').textContent = 
                Math.round(summary.session_duration_minutes || 0) + 'm';
            document.getElementById('correctPercent').textContent = 
                (summary.correct_posture_percent || 0).toFixed(1) + '%';
            document.getElementById('alarms').textContent = 
                summary.alarms_triggered || 0;
        }
        
        function requestSummary() {
            socket.emit('request_summary');
        }
        
        function requestReport() {
            socket.emit('request_report');
        }
        
        function showNotification(message, level) {
            alert(`[${level.toUpperCase()}] ${message}`);
        }
        
        // Request data every 5 seconds as fallback
        setInterval(() => {
            if (socket.connected) {
                socket.emit('request_realtime');
            }
        }, 5000);
    </script>
</body>
</html>
"""


def create_http_server(port=5000, host='0.0.0.0'):
    """
    Create and return HTTP server instance.
    
    Args:
        port: HTTP port number (default: 5000)
        host: Host address (default: '0.0.0.0' for all interfaces)
    
    Returns:
        PostureHTTPServer instance or None if Flask unavailable
    """
    if not HTTP_SERVER_AVAILABLE:
        print("HTTP server not available. Install with: pip install flask flask-socketio flask-cors")
        return None
    
    try:
        server = PostureHTTPServer(port=port, host=host)
        return server
    except Exception as e:
        print(f"Failed to create HTTP server: {e}")
        return None


if __name__ == "__main__":
    # Test HTTP server
    print("Starting HTTP server test...")
    server = create_http_server(port=5000)
    
    if server:
        # Simulate some test data
        import threading
        def send_test_data():
            time.sleep(2)
            for i in range(10):
                test_data = {
                    "posture_class": "R1" if i % 2 == 0 else "W1",
                    "confidence": 0.85,
                    "is_correct": i % 2 == 0,
                    "timestamp": time.time(),
                    "slot_info": {
                        "type": "right" if i % 2 == 0 else "wrong",
                        "remaining": 5.0
                    },
                    "alarm_info": {
                        "active": False,
                        "level": 0,
                        "state": "NORMAL"
                    }
                }
                server.update_realtime_data(test_data)
                time.sleep(2)
        
        threading.Thread(target=send_test_data, daemon=True).start()
        server.start_server(debug=True)
    else:
        print("HTTP server not available")

