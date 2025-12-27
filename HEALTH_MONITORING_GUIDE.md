# Health Monitoring & Disease Prediction System

## Overview

The enhanced posture detection system now includes comprehensive health monitoring that:
- **Tracks time** spent in each posture (especially wrong postures)
- **Predicts probable diseases** based on prolonged exposure to wrong postures
- **Triggers alarms** when wrong postures are held too long
- **Provides positive feedback** when maintaining correct postures
- **Generates health reports** with session summaries

## Features

### 1. Time Tracking
- Automatically tracks time spent in each posture class
- Shows real-time duration in current posture
- Maintains session statistics (total time, correct/wrong ratio)

### 2. Disease Prediction
Based on medical research, the system predicts probable diseases when wrong postures are maintained:

#### W1 - Thoracic Hunch (Tech Neck)
- **15 min**: Text Neck Syndrome (low risk)
- **30 min**: Cervical Strain (moderate risk)
- **60 min**: Forward Head Posture Syndrome (high risk)
- **120 min**: Chronic Neck Pain (high risk)

#### W2 - Forward Head
- **20 min**: Tension Headaches (moderate risk)
- **45 min**: Cervical Disc Degeneration (high risk)
- **90 min**: TMJ Disorders (moderate risk)

#### W3 - Deep Forward Lean
- **15 min**: Muscle Fatigue (low risk)
- **30 min**: Lower Back Pain (moderate risk)
- **90 min**: Lumbar Disc Herniation (high risk)
- **120 min**: Sciatica (high risk)

#### W4 - Asymmetric Shoulder
- **45 min**: Shoulder Impingement (moderate risk)
- **90 min**: Rotator Cuff Injury (high risk)
- **180 min**: Scoliosis Progression (high risk)

#### W5 - Leg Crossed
- **30 min**: Pelvic Tilt (moderate risk)
- **45 min**: Lower Back Strain (moderate risk)
- **60 min**: Hip Pain (moderate risk)

#### W6 - Slouched
- **60 min**: Chronic Back Pain (moderate risk)
- **90 min**: Reduced Lung Capacity (moderate risk)
- **120 min**: Kyphosis (high risk)

#### W7 - Twisted Trunk >35°
- **30 min**: Muscle Spasms (moderate risk)
- **45 min**: Spinal Misalignment (high risk)
- **90 min**: Disc Degeneration (high risk)

#### W8 - Crossed-Legs Pelvic Tilt
- **30 min**: Lower Back Pain (moderate risk)
- **60 min**: Pelvic Floor Dysfunction (moderate risk)
- **90 min**: Hip Joint Problems (high risk)

#### W9 - Excessive Recline
- **45 min**: Neck Strain (moderate risk)
- **60 min**: Reduced Circulation (low risk)

#### W10 - Monitor Too Low
- **20 min**: Eye Strain (low risk)
- **30 min**: Cervical Strain (moderate risk)

### 3. Alarm System

Three-level alarm system:

- **Immediate Alert** (15 minutes): Single beep, visual warning
- **Warning** (30 minutes): Double beep, stronger visual warning
- **Critical** (60+ minutes): Triple beep, critical visual warning + disease risks displayed

Alarms include:
- Sound alerts (Windows beeps)
- Visual warnings on screen
- Disease risk notifications
- Time exposure information

### 4. Positive Feedback

When maintaining correct postures (R1-R10), the system provides:
- Encouraging messages after 1+ minute
- Health benefits information
- Visual green indicators
- Time tracking for good posture habits

### 5. Session Reports

Automatic and manual session saving:
- Total session duration
- Time in correct vs wrong postures
- Percentage breakdown
- Top wrong postures
- Number of alarms triggered
- Complete posture breakdown

## Usage

### Running with Health Monitoring

```bash
python detect.py
```

Health monitoring is **enabled by default**.

### Controls

- **'q'** - Quit and save session report
- **'r'** - Reset session (start new tracking)
- **'s'** - Show current session summary
- **'h'** - Save health report to JSON file
- **'d'** - Toggle debug mode

### Display Information

The screen shows:
1. **Current Posture**: Detected class (R1-R10 or W1-W10)
2. **Status**: CORRECT (green) or WRONG (red)
3. **Confidence**: Percentage with color coding
4. **Time in Current Posture**: Minutes and seconds
5. **Alarm Warnings**: Visual and text warnings for wrong postures
6. **Disease Risks**: Predicted diseases based on exposure time
7. **Positive Feedback**: Encouraging messages for correct postures

### Example Session Output

```
=== Real-Time Posture Detection ===
Press 'q' to quit
Press 'r' to reset prediction history
Press 's' to show session summary
Press 'd' to toggle debug mode
Press 'h' to save health report

[After session ends]

==================================================
SESSION ENDED - FINAL SUMMARY
==================================================
Report saved to: posture_session_20241203_143022.json
Total Time: 45.3 minutes
Correct Posture: 68.5%
Wrong Posture: 14.2 minutes
Alarms Triggered: 3

Top Wrong Postures:
  W1: 8.5 minutes
  W3: 4.2 minutes
  W6: 1.5 minutes
==================================================
```

## Health Report Format

Saved JSON files contain:
```json
{
  "session_start": "2024-12-03T14:30:22",
  "session_end": "2024-12-03T15:15:45",
  "summary": {
    "session_duration_minutes": 45.3,
    "correct_posture_percent": 68.5,
    "correct_time_minutes": 31.0,
    "wrong_time_minutes": 14.2,
    "alarms_triggered": 3,
    "posture_changes": 12,
    "top_wrong_postures": [
      ["W1", 8.5],
      ["W3", 4.2]
    ]
  },
  "posture_times": {
    "R1": 25.3,
    "W1": 8.5,
    "W3": 4.2
  },
  "session_data": [...]
}
```

## Recommendations

### For Users

1. **Aim for 70%+ correct posture time** during work sessions
2. **Take breaks** when alarms trigger (every 15-30 minutes)
3. **Adjust posture** immediately when warnings appear
4. **Review reports** weekly to identify patterns
5. **Set goals** to reduce time in top wrong postures

### For Health Professionals

- Use session reports to track patient progress
- Identify problematic postures for targeted interventions
- Monitor improvement over time
- Correlate with reported pain/discomfort

## Medical Disclaimer

⚠️ **Important**: This system provides **predictive risk assessment** based on posture duration and medical research. It is NOT a medical diagnosis tool. Always consult healthcare professionals for:
- Actual medical conditions
- Treatment recommendations
- Pain management
- Chronic issues

The disease predictions are based on:
- Medical research on posture-related health issues
- Occupational health guidelines
- Ergonomic best practices

## Customization

You can customize alarm thresholds in `health_monitor.py`:

```python
self.alarm_thresholds = {
    'immediate': 15,  # Change to your preference (minutes)
    'warning': 30,
    'critical': 60,
}
```

You can also adjust disease risk thresholds in the `disease_risks` dictionary.

## Troubleshooting

### No Sound Alerts
- Windows: Should work automatically
- Linux/Mac: Install system sound libraries or disable sound alerts

### Reports Not Saving
- Check file permissions in current directory
- Ensure you have write access

### Alarms Too Frequent
- Increase alarm thresholds in `health_monitor.py`
- Adjust cooldown period in `detect.py` (default: 5 seconds)

## Future Enhancements

Potential additions:
- Daily/weekly trend analysis
- Posture improvement suggestions
- Integration with fitness trackers
- Mobile app version
- Cloud-based reporting
- AI-powered personalized recommendations

