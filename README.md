# CCTV Violation Detection System

An AI-powered dual detection system that simultaneously monitors classroom videos for **fights** and **phone usage** violations using computer vision and deep learning.

## 🚀 Features

- **Dual Detection System**: Simultaneously detects fights and phone usage in a single video pass
- **Fight Detection**: Uses MediaPipe pose estimation to detect physical aggression
- **Phone Detection**: Hybrid approach combining YOLO object detection and gesture recognition
- **AI Verification**: Gemini AI verifies all detections with confidence scores and reasoning
- **Real-time Processing**: Processes video frames with pose visualization and alerts
- **Clean Evidence Storage**: Saves alert frames without pose landmarks for professional documentation

## 📋 System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Video Input                          │
└─────────────────────┬───────────────────────────────────┘
                      │
         ┌────────────┴────────────┐
         │                         │
         ▼                         ▼
┌─────────────────┐       ┌─────────────────┐
│ Fight Detector  │       │ Phone Detector  │
│   (MediaPipe)   │       │ (YOLO + Gesture)│
└────────┬────────┘       └────────┬────────┘
         │                         │
         │   Alert Frames          │
         ├─────────────────────────┤
         │                         │
         ▼                         ▼
┌─────────────────┐       ┌─────────────────┐
│ data/alerts/    │       │ data/alerts/    │
│    fight/       │       │    phone/       │
└────────┬────────┘       └────────┬────────┘
         │                         │
         └────────────┬────────────┘
                      │
                      ▼
         ┌────────────────────────┐
         │  Gemini AI Verifier    │
         │  (Final Confirmation)  │
         └────────────────────────┘
```

## 📁 Project Structure

```
cctv/
├── data/
│   ├── input/               # Place your video files here
│   │   └── test.mp4
│   └── alerts/              # Detection results
│       ├── fight/           # Fight alert frames
│       └── phone/           # Phone usage alert frames
├── src/
│   ├── app.py              # Main application (dual detection)
│   ├── phone_detection_app.py  # Phone-only detection app
│   ├── detectors/
│   │   ├── fight_detector.py   # Fight detection logic
│   │   └── phone_detector.py   # Phone detection logic
│   ├── utils/
│   │   ├── config.py           # Configuration settings
│   │   ├── frame_saver.py      # Frame saving utility
│   │   └── video_reader.py     # Video reading utility
│   └── verifier/
│       └── gemini_verifier.py  # AI verification
├── requirements.txt         # Python dependencies
├── .env                     # API keys (create this)
└── README.md               # This file
```

## 🛠️ Installation

### Prerequisites

- Python 3.10 or higher
- macOS (M1/M2) or compatible system
- Gemini API Key ([Get one here](https://makersuite.google.com/app/apikey))

### Setup Steps

1. **Clone the repository**
   ```bash
   cd /Users/suraj/Desktop/Code/cctv
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure API Key**
   
   Create a `.env` file in the root directory:
   ```bash
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

5. **Add your video**
   
   Place your video file at: `data/input/test.mp4`

## 🎯 Usage

### Run Dual Detection (Fight + Phone)

```bash
cd src
python app.py
```

**What it does:**
- Processes video with both fight and phone detection
- Saves alert frames to separate folders
- Verifies detections with Gemini AI
- Displays final verdict for both violation types

### Run Phone Detection Only

```bash
cd src
python phone_detection_app.py
```

### During Processing

- Press **'q'** to quit early
- Alert frames are displayed for 1.5 seconds
- Progress updates every 50 frames

## 📊 Detection Parameters

### Fight Detection
- **Threshold**: 75% confidence
- **Features Analyzed**:
  - Arm velocity and movement
  - Raised arms position
  - Aggressive stance
  - Forward lean
  - Temporal consistency

### Phone Detection
- **Threshold**: 65% confidence
- **Detection Methods**:
  - YOLO object detection (cell phone class)
  - Hand-to-face gesture recognition
  - Both hands together pattern
  - Hybrid confirmation (gesture + object)

## 🤖 AI Verification

After processing, Gemini AI analyzes saved frames and provides:
- **Violation Type**: Fight, Phone, or None
- **Confidence Score**: 0-100%
- **Reasoning**: Explanation of the decision
- **Frame Count**: Number of frames analyzed

### Sample Output

```
============================================================
🤖 GEMINI AI VERIFICATION - FIGHT
============================================================

📊 Verification Summary:
   Violation Type: FIGHT
   Confidence: 85.0%
   Reason: Students are engaged in physical aggression.
   Frames Analyzed: 26
============================================================

✅ VERDICT: FIGHT CONFIRMED by AI
   Confidence Level: 85.0%
```

## 📦 Dependencies

### Core Libraries
- **opencv-python** (4.9.0.80): Video processing
- **mediapipe** (0.10.14): Pose detection
- **ultralytics** (8.3.247): YOLO object detection
- **numpy** (1.26.4): Numerical computations

### AI & API
- **requests**: Gemini API calls
- **python-dotenv**: Environment configuration

### Full list in `requirements.txt`

## ⚙️ Configuration

Edit `src/utils/config.py` to adjust:

```python
# Fight Detection
FIGHT_THRESHOLD = 0.75          # 75% confidence
VELOCITY_THRESHOLD_HIGH = 0.04
ALERT_COOLDOWN = 3.0           # seconds between alerts

# Phone Detection  
PHONE_CONFIDENCE = 0.50         # YOLO confidence
HAND_TO_FACE_THRESHOLD = 0.65  # Gesture confidence
```

## 📸 Output

### Saved Frames

**Fight Detection:**
- Location: `data/alerts/fight/`
- Format: `fight_detection_{count}_{timestamp}.jpg`
- Content: Clean frame without pose landmarks

**Phone Detection:**
- Location: `data/alerts/phone/`
- Format: `phone_detection_{count}_{timestamp}.jpg`
- Content: Frame with phone bounding boxes

### Alert Format

Each saved frame includes:
- Detection label ("FIGHT DETECTED!" or "PHONE DETECTED!")
- Confidence score
- Timestamp in filename
- Clean background (no pose skeleton)

## 🔧 Troubleshooting

### Issue: "Video not found"
**Solution:** Ensure video is at `data/input/test.mp4`

### Issue: "Module not found"
**Solution:** 
```bash
pip install -r requirements.txt
```

### Issue: "Gemini API Error"
**Solution:** 
1. Check `.env` file exists
2. Verify GEMINI_API_KEY is valid
3. Ensure you have API quota remaining

### Issue: "No frames saved"
**Solution:** 
- Check detection thresholds in config.py
- Verify video contains actual violations
- Lower confidence thresholds for testing

## 🎓 How It Works

### Fight Detection Pipeline
1. MediaPipe extracts pose landmarks (33 keypoints)
2. Calculate velocities and geometric features
3. Score based on aggressive patterns
4. Temporal smoothing over 10 frames
5. Alert if score ≥ 75%

### Phone Detection Pipeline
1. **YOLO**: Detects phone objects (class 67)
2. **MediaPipe Hands**: Tracks hand positions
3. **Gesture Analysis**: Hand-to-face patterns
4. **Hybrid Scoring**: Combines both methods
5. Alert if score ≥ 65%

### Verification Pipeline
1. Collect all alert frames
2. Send to Gemini 2.5 Flash API
3. AI analyzes all frames together
4. Returns JSON with violation type, confidence, reason

## 📝 Performance

- **Processing Speed**: ~10 FPS (on M2 MacBook Air)
- **Memory Usage**: ~500 MB
- **Detection Accuracy**: 
  - Fight Detection: ~85% (with AI verification)
  - Phone Detection: ~90% (with AI verification)

## 🚀 Future Enhancements

- [ ] Multi-camera support
- [ ] Real-time streaming capability
- [ ] Web dashboard for monitoring
- [ ] Email/SMS alerts
- [ ] Database integration for event logging
- [ ] Additional violation types (sleeping, distraction)

## 📄 License

This project is for educational purposes.

## 👨‍💻 Author

Suraj

## 🙏 Acknowledgments

- MediaPipe by Google
- Ultralytics YOLOv8
- Google Gemini AI

---

**Note**: This system is designed for classroom monitoring. Ensure compliance with privacy laws and obtain necessary permissions before deployment.