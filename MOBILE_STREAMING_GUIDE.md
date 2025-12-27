# Mobile Streaming Guide

This guide explains how to stream posture detection data to your phone using either Bluetooth (Raspberry Pi) or HTTP/WebSocket (Windows/Raspberry Pi).

## Quick Start

### Option 1: HTTP/WebSocket (Recommended for Testing)

Works on **both Windows and Raspberry Pi**. Easiest to set up and test.

```bash
# Install dependencies
pip install flask flask-socketio flask-cors

# Run with HTTP server
python detect.py --http

# Or specify custom port
python detect.py --http --port=8080
```

Then open in your phone browser:
- `http://YOUR_COMPUTER_IP:5000`
- Example: `http://192.168.1.100:5000`

### Option 2: Bluetooth (Raspberry Pi Only)

For production on Raspberry Pi:

```bash
# Install dependencies
sudo apt-get install python3-bluez libbluetooth-dev
pip3 install pybluez2

# Run with Bluetooth
python3 detect.py --bluetooth
```

## Finding Your IP Address

### Windows:
```powershell
ipconfig
# Look for "IPv4 Address" under your network adapter
# Example: 192.168.1.100
```

### Linux/Raspberry Pi:
```bash
ifconfig
# Or
hostname -I
# Example: 192.168.1.100
```

## Mobile App Access

### Method 1: Web Browser (Easiest)

1. **Start the server:**
   ```bash
   python detect.py --http
   ```

2. **Find your computer's IP address** (see above)

3. **On your phone:**
   - Connect to the same Wi-Fi network as your computer
   - Open browser (Chrome, Safari, etc.)
   - Go to: `http://YOUR_IP:5000`
   - Example: `http://192.168.1.100:5000`

4. **The web interface will:**
   - Show real-time posture detection
   - Display confidence scores
   - Show 10-second slot information
   - Display alarm status
   - Show session summary
   - Update automatically via WebSocket

### Method 2: Native Mobile App

You can create a native app that connects to the HTTP API or WebSocket.

#### Android Example (Kotlin):

```kotlin
// Add to build.gradle
implementation("io.socket:socket.io-client:2.1.0")

// Connect to WebSocket
val socket = IO.socket("http://YOUR_IP:5000")
socket.connect()

// Listen for real-time data
socket.on("realtime") { args ->
    val data = args[0] as JSONObject
    // Update UI with posture data
    runOnUiThread {
        updatePostureDisplay(data)
    }
}

// Request summary
socket.emit("request_summary")
socket.on("summary") { args ->
    val summary = args[0] as JSONObject
    // Display summary
}
```

#### iOS Example (Swift):

```swift
// Add Socket.IO client via CocoaPods or SPM
import SocketIO

// Connect to WebSocket
let manager = SocketManager(socketURL: URL(string: "http://YOUR_IP:5000")!)
let socket = manager.defaultSocket
socket.connect()

// Listen for real-time data
socket.on("realtime") { data, ack in
    if let json = data[0] as? [String: Any] {
        // Update UI with posture data
        DispatchQueue.main.async {
            updatePostureDisplay(json)
        }
    }
}

// Request summary
socket.emit("request_summary")
socket.on("summary") { data, ack in
    if let json = data[0] as? [String: Any] {
        // Display summary
    }
}
```

## API Endpoints

### HTTP REST API:

- `GET /api/realtime` - Get latest real-time data
- `GET /api/summary` - Get session summary
- `GET /api/report` - Get full health report
- `GET /api/history` - Get recent data history
- `GET /api/status` - Get server status

### WebSocket Events:

**Client → Server:**
- `request_realtime` - Request latest real-time data
- `request_summary` - Request session summary
- `request_report` - Request full health report

**Server → Client:**
- `realtime` - Real-time posture data (sent automatically)
- `summary` - Session summary
- `report` - Full health report
- `notification` - Notifications and alerts

## Data Format

### Real-time Data:
```json
{
  "type": "realtime",
  "timestamp": 1234567890.123,
  "data": {
    "posture_class": "R1",
    "confidence": 0.85,
    "is_correct": true,
    "timestamp": 1234567890.123,
    "slot_info": {
      "type": "right",
      "remaining": 5.2,
      "right_frames": 15,
      "wrong_frames": 2,
      "total_frames": 17
    },
    "alarm_info": {
      "active": false,
      "level": 0,
      "state": "NORMAL",
      "wrong_slots_2min": 2,
      "red_intensity": 0.0,
      "buzzer_frequency": 0,
      "buzzer_duration": 0,
      "recovery_progress": 0.0
    }
  }
}
```

## Troubleshooting

### Can't Connect from Phone

1. **Check firewall:**
   ```bash
   # Windows: Allow Python through firewall
   # Linux: 
   sudo ufw allow 5000
   ```

2. **Verify same network:**
   - Phone and computer must be on same Wi-Fi network
   - Check IP addresses match network range

3. **Test connection:**
   ```bash
   # From phone browser, try:
   http://YOUR_IP:5000/api/status
   # Should return JSON with server status
   ```

### WebSocket Not Working

1. **Check browser console** for errors
2. **Verify Socket.IO version** matches (4.5.4)
3. **Try HTTP polling** as fallback:
   ```javascript
   const socket = io('http://YOUR_IP:5000', {
       transports: ['polling']
   });
   ```

### Port Already in Use

```bash
# Use different port
python detect.py --http --port=8080
```

## Security Notes

- **Development:** HTTP server is fine for local network
- **Production:** Use HTTPS and authentication
- **Firewall:** Only allow access from trusted networks
- **Bluetooth:** More secure but requires pairing

## Performance

- **Update rate:** Real-time data sent every 500ms (2 updates/second)
- **WebSocket:** More efficient than HTTP polling
- **Bandwidth:** ~1-2 KB per update
- **Mobile data:** Can use mobile hotspot if on same network

## Example Usage

### Start Detection with HTTP Streaming:
```bash
python detect.py --http --debug
```

### Access from Phone:
1. Open browser: `http://192.168.1.100:5000`
2. See real-time posture detection
3. View session summary
4. Get health reports

### Multiple Devices:
- Multiple phones can connect simultaneously
- All receive real-time updates
- Each can request summaries/reports independently

## Next Steps

1. **Customize web interface:** Edit `HTML_INTERFACE` in `http_server.py`
2. **Create native app:** Use API endpoints or WebSocket
3. **Add authentication:** Secure the server for production
4. **Deploy to Raspberry Pi:** Use HTTP or Bluetooth for production

