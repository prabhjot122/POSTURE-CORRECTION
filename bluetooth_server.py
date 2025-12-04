"""
Bluetooth Server for Posture Detection System
Streams real-time posture data and health reports to mobile app via Bluetooth.
Designed for Raspberry Pi with camera.

Installation on Raspberry Pi:
    sudo apt-get update
    sudo apt-get install -y python3-pip python3-bluez
    pip3 install pybluez2  # or use bluetooth library
    
    # Make Bluetooth discoverable
    sudo bluetoothctl
    > power on
    > discoverable on
    > pairable on
"""

import json
import time
import threading
from datetime import datetime
from collections import deque

# Try to import Bluetooth libraries
try:
    import bluetooth
    BLUETOOTH_AVAILABLE = True
except ImportError:
    try:
        from bluetooth import *
        BLUETOOTH_AVAILABLE = True
    except ImportError:
        BLUETOOTH_AVAILABLE = False
        print("Warning: Bluetooth library not available. Install with: pip install pybluez2")


class PostureBluetoothServer:
    """
    Bluetooth server that streams posture detection data to mobile app.
    """
    
    def __init__(self, port=1, device_name="PostureMonitor"):
        """
        Initialize Bluetooth server.
        
        Args:
            port: RFCOMM port (default: 1)
            device_name: Bluetooth device name
        """
        if not BLUETOOTH_AVAILABLE:
            raise RuntimeError("Bluetooth library not available. Install pybluez2.")
        
        self.port = port
        self.device_name = device_name
        self.server_socket = None
        self.client_socket = None
        self.client_address = None
        self.is_running = False
        self.is_connected = False
        
        # Data buffers
        self.realtime_data_queue = deque(maxlen=100)  # Buffer for real-time data
        self.latest_data = None
        
        # Threading
        self.server_thread = None
        self.send_thread = None
        
        print(f"Bluetooth Server initialized on port {port}")
    
    def start_server(self):
        """Start Bluetooth server in a separate thread."""
        if self.is_running:
            print("Server already running")
            return
        
        self.is_running = True
        self.server_thread = threading.Thread(target=self._server_loop, daemon=True)
        self.server_thread.start()
        print(f"Bluetooth server started. Device: {self.device_name}")
        print(f"Waiting for connection on port {self.port}...")
    
    def stop_server(self):
        """Stop Bluetooth server and close connections."""
        self.is_running = False
        self.is_connected = False
        
        if self.client_socket:
            try:
                self.client_socket.close()
            except:
                pass
        
        if self.server_socket:
            try:
                self.server_socket.close()
            except:
                pass
        
        print("Bluetooth server stopped")
    
    def _server_loop(self):
        """Main server loop - accepts connections."""
        try:
            # Create server socket
            self.server_socket = bluetooth.BluetoothSocket(bluetooth.RFCOMM)
            self.server_socket.bind(("", self.port))
            self.server_socket.listen(1)
            
            print(f"Bluetooth server listening on port {self.port}")
            
            while self.is_running:
                try:
                    print("Waiting for Bluetooth connection...")
                    self.client_socket, self.client_address = self.server_socket.accept()
                    self.is_connected = True
                    print(f"Connected to {self.client_address}")
                    
                    # Start sending data thread
                    if self.send_thread is None or not self.send_thread.is_alive():
                        self.send_thread = threading.Thread(target=self._send_data_loop, daemon=True)
                        self.send_thread.start()
                    
                    # Handle client messages
                    self._handle_client()
                    
                except bluetooth.BluetoothError as e:
                    if self.is_running:
                        print(f"Bluetooth error: {e}")
                        time.sleep(1)
                except Exception as e:
                    if self.is_running:
                        print(f"Connection error: {e}")
                        time.sleep(1)
                finally:
                    self.is_connected = False
                    if self.client_socket:
                        try:
                            self.client_socket.close()
                        except:
                            pass
                    print("Client disconnected")
        
        except Exception as e:
            print(f"Server error: {e}")
            self.is_running = False
    
    def _handle_client(self):
        """Handle incoming messages from client."""
        try:
            while self.is_connected and self.is_running:
                try:
                    # Receive request (with timeout)
                    self.client_socket.settimeout(1.0)
                    data = self.client_socket.recv(1024)
                    
                    if not data:
                        break
                    
                    # Parse request
                    try:
                        request = json.loads(data.decode('utf-8'))
                        self._process_request(request)
                    except json.JSONDecodeError:
                        # Echo back if not JSON
                        response = {"status": "error", "message": "Invalid JSON"}
                        self._send_json(response)
                
                except bluetooth.BluetoothError:
                    # Timeout or connection lost
                    break
                except Exception as e:
                    print(f"Error handling client: {e}")
                    break
        
        except Exception as e:
            print(f"Client handler error: {e}")
    
    def _process_request(self, request):
        """Process client request and send response."""
        request_type = request.get('type', '')
        
        if request_type == 'get_realtime':
            # Send latest real-time data
            if self.latest_data:
                self._send_json(self.latest_data)
            else:
                self._send_json({"status": "no_data"})
        
        elif request_type == 'get_summary':
            # Request session summary (will be set by update_summary)
            summary = getattr(self, 'session_summary', None)
            if summary:
                response = {
                    "type": "summary",
                    "data": summary
                }
                self._send_json(response)
            else:
                self._send_json({"status": "no_summary"})
        
        elif request_type == 'get_report':
            # Request full health report
            report = getattr(self, 'health_report', None)
            if report:
                response = {
                    "type": "report",
                    "data": report
                }
                self._send_json(response)
            else:
                self._send_json({"status": "no_report"})
        
        elif request_type == 'ping':
            # Health check
            self._send_json({"status": "ok", "timestamp": time.time()})
        
        else:
            self._send_json({"status": "error", "message": f"Unknown request type: {request_type}"})
    
    def _send_data_loop(self):
        """Continuously send real-time data to client."""
        while self.is_connected and self.is_running:
            try:
                if self.latest_data:
                    # Send latest real-time data
                    self._send_json(self.latest_data)
                
                time.sleep(0.5)  # Send every 500ms (2 updates per second)
            
            except Exception as e:
                if self.is_connected:
                    print(f"Error sending data: {e}")
                break
    
    def _send_json(self, data):
        """Send JSON data to client."""
        if not self.is_connected or not self.client_socket:
            return
        
        try:
            json_str = json.dumps(data) + "\n"  # Add newline as delimiter
            self.client_socket.send(json_str.encode('utf-8'))
        except Exception as e:
            print(f"Error sending JSON: {e}")
            self.is_connected = False
    
    def update_realtime_data(self, posture_data):
        """
        Update real-time posture data to stream.
        
        Args:
            posture_data: dict with keys:
                - posture_class: str (e.g., 'R1', 'W1')
                - confidence: float (0-1)
                - is_correct: bool
                - timestamp: float
                - slot_info: dict (from health_monitor.get_slot_info())
                - alarm_info: dict (from health_monitor.check_alarms())
        """
        data = {
            "type": "realtime",
            "timestamp": time.time(),
            "data": posture_data
        }
        
        self.latest_data = data
        self.realtime_data_queue.append(data)
    
    def update_summary(self, summary):
        """
        Update session summary.
        
        Args:
            summary: dict from health_monitor.get_session_summary()
        """
        self.session_summary = {
            "type": "summary",
            "timestamp": time.time(),
            "data": summary
        }
    
    def update_health_report(self, report):
        """
        Update full health report.
        
        Args:
            report: dict with full session data
        """
        self.health_report = {
            "type": "report",
            "timestamp": time.time(),
            "data": report
        }
    
    def send_notification(self, message, level="info"):
        """
        Send notification to client.
        
        Args:
            message: str - notification message
            level: str - 'info', 'warning', 'error'
        """
        notification = {
            "type": "notification",
            "timestamp": time.time(),
            "level": level,
            "message": message
        }
        
        if self.is_connected:
            self._send_json(notification)


# ==========================================
# INTEGRATION WITH DETECT.PY
# ==========================================

def create_bluetooth_server(port=1):
    """
    Create and start Bluetooth server.
    
    Args:
        port: RFCOMM port number (default: 1)
    
    Returns:
        PostureBluetoothServer instance or None if Bluetooth unavailable
    """
    if not BLUETOOTH_AVAILABLE:
        print("Bluetooth not available. Install with: pip install pybluez2")
        return None
    
    try:
        server = PostureBluetoothServer(port=port)
        server.start_server()
        return server
    except Exception as e:
        print(f"Failed to start Bluetooth server: {e}")
        return None


# ==========================================
# EXAMPLE USAGE
# ==========================================

if __name__ == "__main__":
    # Test Bluetooth server
    print("Starting Bluetooth server test...")
    
    server = create_bluetooth_server(port=1)
    
    if server:
        try:
            # Simulate real-time data updates
            print("Simulating data updates...")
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
                        "level": 0
                    }
                }
                server.update_realtime_data(test_data)
                time.sleep(1)
            
            print("Test complete. Press Ctrl+C to stop.")
            while True:
                time.sleep(1)
        
        except KeyboardInterrupt:
            print("\nStopping server...")
            server.stop_server()
    else:
        print("Bluetooth server not available")

