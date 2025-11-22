# SignSpeak - Sign Language Recognition Web App

A real-time sign language recognition application built with React, FastAPI, and MediaPipe. Recognizes hand gestures for letters A-Z with AI-powered predictions and text-to-speech capabilities.

## Features

- **Real-time Hand Detection**: Uses MediaPipe for accurate hand landmark detection
- **Letter Recognition**: AI-powered recognition of sign language letters (A-Z)
- **Live Camera Feed**: Real-time webcam integration with mirrored display
- **Prediction Confidence**: Shows confidence scores for each prediction
- **Text-to-Speech**: Browser-based TTS to speak recognized letters
- **Dataset Capture Tool**: Build custom training datasets with ease
- **Model Training**: Train custom models on captured data
- **Modern UI**: Clean, responsive interface with smooth animations

## Tech Stack

### Frontend
- **React 19** with React Router
- **Shadcn/UI** components
- **Tailwind CSS** for styling
- **Axios** for API calls
- **Lucide React** for icons
- **Web Speech API** for text-to-speech

### Backend
- **FastAPI** for REST API
- **MediaPipe** for hand detection and landmark extraction
- **OpenCV** for image processing
- **TensorFlow/Keras** for ML model capabilities
- **MongoDB** for dataset storage
- **Motor** for async MongoDB operations

## Quick Start

### Recognition Mode
1. Click **Recognize** tab
2. Click **Start Camera**
3. Show hand signs in front of camera
4. View predictions and click **Speak Text**

### Capture Data Mode
1. Click **Capture Data** tab
2. Start camera and select letter
3. Click **Capture** to save samples
4. Click **Train Model** when ready

## API Endpoints

- `POST /api/detect-hand` - Detect hand in image
- `POST /api/predict-letter` - Predict sign language letter
- `POST /api/dataset/save` - Save training sample
- `GET /api/dataset/stats` - Get dataset statistics
- `POST /api/train` - Train model

## Usage Tips

- Ensure good lighting
- Keep hand within frame
- Hold sign steady
- Capture multiple samples per letter
- Grant camera permissions

---

Built with Emergent Platform
