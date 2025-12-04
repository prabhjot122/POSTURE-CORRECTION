# Troubleshooting Low Confidence in Posture Detection

## Why Confidence Might Be Low

There are several reasons why the detection confidence might be low:

### 1. **Model Output Format Issue** ✅ FIXED
- **Problem**: The model might already output softmax probabilities, but we were applying softmax again
- **Solution**: Added automatic detection - if output sums to ~1.0, it's already probabilities
- **Status**: Fixed in latest version

### 2. **MediaPipe to Keypoint Conversion Mismatch**
- **Problem**: MediaPipe landmarks might not perfectly match your training data format
- **Training Data**: Your JSON files use absolute pixel coordinates
- **MediaPipe**: Uses normalized coordinates (0-1) that we convert to pixels
- **Impact**: Small coordinate differences can affect angle calculations

**Solutions**:
- Ensure camera is positioned at **45-60° side angle** (same as training data)
- Make sure full body is visible in frame
- Good lighting is essential for accurate pose detection

### 3. **Feature Extraction Issues**
The model uses 5 geometric features:
- Neck angle (neck to ear vs vertical)
- Trunk angle (hip to shoulder vs vertical)
- Hip angle (shoulder-hip-knee joint)
- Knee angle (hip-knee-ankle joint)
- Elbow angle (shoulder-elbow-wrist joint)

**If any of these are missing or inaccurate, confidence drops.**

**Check**:
- Are all key body parts visible? (neck, shoulders, hips, knees, ankles, elbows, wrists, ears)
- Is the person facing the correct direction? (side view preferred)
- Are limbs not occluded?

### 4. **Camera Angle/View Mismatch**
- **Training Data**: Likely captured from side view (45-60° angle)
- **Real-time**: If camera is front-facing or wrong angle, features won't match

**Solution**: Position camera at side view angle matching training data

### 5. **Model Training Quality**
- If model accuracy during training was low, confidence will be low
- Check training accuracy from `train_advanced_posture_nn.py` output
- More training data = better confidence

### 6. **Quantization Effects**
- Quantized models (int8) may have slightly lower accuracy
- This is normal but can reduce confidence by 5-10%

## How to Diagnose

### Enable Debug Mode

Run with debug flag:
```bash
python detect.py --debug
```

Or press **'d'** during detection to toggle debug mode.

Debug output shows:
- Extracted features (5 angles)
- Number of missing features
- Raw probabilities for all classes
- Top 3 predictions with confidence

### Check Feature Quality

In debug mode, look for:
- **Missing features (-1.0)**: Should be < 3
- **Feature values**: Should be reasonable angles (0-180°)
- **Probability distribution**: Is it spread across many classes? (low confidence) or concentrated? (high confidence)

## Improving Confidence

### 1. **Better Camera Setup**
- Position camera at **45-60° side angle**
- Ensure full body is visible
- Good, even lighting
- Person should be seated in chair (matching training data)

### 2. **Check Model Training**
Run training again and check:
- Final validation accuracy (should be >70% for good confidence)
- Classification report - are classes well-separated?
- Consider training longer or with more data

### 3. **Adjust Detection Parameters**

You can modify in `detect.py`:
- **Prediction smoothing**: Increase `maxlen` in `deque(maxlen=10)` for more stable predictions
- **Confidence threshold**: Add minimum confidence threshold to filter low-confidence predictions

### 4. **Feature Validation**
Add checks to ensure features are valid:
```python
# In GeometryEngine.extract_features()
# Check if angles are in reasonable range
if f_neck > 90 or f_trunk > 180 or f_hip > 180:
    # Likely bad keypoint detection
    return [-1.0] * 5  # Mark as invalid
```

### 5. **Retrain with More Data**
- Collect more training images matching your use case
- Ensure training data matches real-world camera setup
- Add data augmentation during training

## Expected Confidence Levels

- **High Confidence (>70%)**: Model is very certain
- **Medium Confidence (40-70%)**: Model is somewhat certain, but other classes are possible
- **Low Confidence (<40%)**: Model is uncertain, might be:
  - Wrong camera angle
  - Missing keypoints
  - Posture not matching training data
  - Poor lighting/visibility

## Quick Fixes

1. **Check camera angle** - Should be side view (45-60°)
2. **Ensure good lighting** - All body parts clearly visible
3. **Full body in frame** - Head to feet should be visible
4. **Stable position** - Person should be still, not moving
5. **Run with debug mode** - See what features are being extracted

## Example Debug Output

```
Extracted features: [12.5, 88.3, 92.1, 95.2, 87.4]
Missing features: 0
Raw probabilities: [0.05, 0.02, 0.15, 0.08, 0.12, 0.18, 0.25, 0.10, 0.03, 0.02]
Top 3 predictions:
  R1: 0.2500
  W3: 0.1800
  R2: 0.1500
```

If probabilities are spread out (like above), confidence will be low. If one class dominates (>0.7), confidence will be high.

