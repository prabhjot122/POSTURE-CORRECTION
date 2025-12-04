# Bluetooth Setup Guide for Raspberry Pi

This guide explains how to set up Bluetooth streaming from the posture detection system to a mobile app.

## Prerequisites

- Raspberry Pi with Bluetooth capability
- Camera connected to Raspberry Pi
- Mobile device with Bluetooth

## Installation

### 1. Install Bluetooth Libraries

```bash
# Update system
sudo apt-get update

# Install Bluetooth dependencies
sudo apt-get install -y python3-pip python3-bluez libbluetooth-dev

# Install Python Bluetooth library
pip3 install pybluez2
# OR
pip3 install pybluez
```

### 2. Configure Bluetooth on Raspberry Pi

```bash
# Enable Bluetooth
sudo systemctl enable bluetooth
sudo systemctl start bluetooth

# Make device discoverable and pairable
sudo bluetoothctl
> power on
> discoverable on
> pairable on
> agent on
> default-agent
> quit
```

### 3. Find Bluetooth MAC Address

```bash
# Get Raspberry Pi Bluetooth MAC address
hciconfig
# Look for "BD Address" - this is your device MAC address
```

## Running with Bluetooth

### Start Detection with Bluetooth

```bash
python3 detect.py --bluetooth
```

Or use the short form:
```bash
python3 detect.py -b
```

### Enable Debug Mode with Bluetooth

```bash
python3 detect.py --bluetooth --debug
```

## Mobile App Connection

### Connection Process

1. **Pair Devices** (if not already paired):
   - On mobile device, go to Bluetooth settings
   - Find and pair with Raspberry Pi (device name: "PostureMonitor" or your Pi's hostname)

2. **Connect from App**:
   - Mobile app should connect to RFCOMM port 1
   - Use Raspberry Pi's Bluetooth MAC address
   - Connection will be established automatically when app connects

### Data Format

The server sends JSON data in the following formats:

#### Real-time Data (sent every 500ms)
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

#### Session Summary (on request)
```json
{
  "type": "summary",
  "timestamp": 1234567890.123,
  "data": {
    "session_duration_minutes": 45.3,
    "correct_posture_percent": 68.5,
    "correct_time_minutes": 31.0,
    "wrong_time_minutes": 14.2,
    "alarms_triggered": 3,
    "posture_changes": 12
  }
}
```

#### Health Report (on request)
```json
{
  "type": "report",
  "timestamp": 1234567890.123,
  "data": {
    "session_start": "2024-12-03T14:30:22",
    "session_end": "2024-12-03T15:15:45",
    "summary": {
      "session_duration_minutes": 45.3,
      "correct_posture_percent": 68.5,
      "correct_time_minutes": 31.0,
      "wrong_time_minutes": 14.2,
      "alarms_triggered": 3,
      "posture_changes": 12
    },
    "session_data": [...]
  }
}
```

#### Notification
```json
{
  "type": "notification",
  "timestamp": 1234567890.123,
  "level": "info",
  "message": "Session ended. Report available."
}
```

## Mobile App Implementation

### Request Types

Send JSON requests to the server:

1. **Get Real-time Data**:
```json
{"type": "get_realtime"}
```

2. **Get Session Summary**:
```json
{"type": "get_summary"}
```

3. **Get Full Report**:
```json
{"type": "get_report"}
```

4. **Health Check**:
```json
{"type": "ping"}
```

### Example Android Connection (Java/Kotlin)

```java
// Connect to Bluetooth device
BluetoothAdapter adapter = BluetoothAdapter.getDefaultAdapter();
BluetoothDevice device = adapter.getRemoteDevice("RASPBERRY_PI_MAC_ADDRESS");
BluetoothSocket socket = device.createRfcommSocketToServiceRecord(UUID.fromString("00001101-0000-1000-8000-00805F9B34FB"));
socket.connect();

// Send request
String request = "{\"type\":\"get_realtime\"}\n";
socket.getOutputStream().write(request.getBytes());

// Read response
BufferedReader reader = new BufferedReader(new InputStreamReader(socket.getInputStream()));
String response = reader.readLine();
JSONObject data = new JSONObject(response);
```

### Example iOS Connection (Swift)

```swift
// Connect to Bluetooth device
let centralManager = CBCentralManager()
let peripheral = // Discover and connect to Raspberry Pi
let characteristic = // Get RFCOMM characteristic

// Send request
let request = "{\"type\":\"get_realtime\"}\n"
peripheral.writeValue(request.data(using: .utf8)!, for: characteristic, type: .withResponse)

// Read response
peripheral.readValue(for: characteristic)
```

## Troubleshooting

### Connection Issues

1. **Cannot connect**:
   - Ensure Bluetooth is enabled on Raspberry Pi
   - Check if device is discoverable: `sudo bluetoothctl show`
   - Verify port is not in use: `sudo lsof -i :1`

2. **Permission denied**:
   ```bash
   sudo usermod -a -G bluetooth $USER
   # Log out and log back in
   ```

3. **Port already in use**:
   - Change port in `bluetooth_server.py`: `PostureBluetoothServer(port=2)`
   - Update mobile app to use new port

### Performance Issues

- Real-time data is sent every 500ms (2 updates/second)
- Reduce update frequency if needed in `bluetooth_server.py`
- Buffer size is limited to 100 messages to prevent memory issues

## Security Notes

- Bluetooth pairing provides basic security
- For production, consider adding authentication
- Data is sent in plain JSON - consider encryption for sensitive data
- Ensure Bluetooth is only enabled when needed

## Testing

Test the Bluetooth server independently:

```bash
python3 bluetooth_server.py
```

This will start a test server that simulates data updates.

## API Reference

See `bluetooth_server.py` for full API documentation:

- `PostureBluetoothServer(port, device_name)` - Initialize server
- `start_server()` - Start server in background thread
- `stop_server()` - Stop server and close connections
- `update_realtime_data(data)` - Update real-time posture data
- `update_summary(summary)` - Update session summary
- `update_health_report(report)` - Update full health report
- `send_notification(message, level)` - Send notification to client

