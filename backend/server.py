from fastapi import FastAPI, APIRouter, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional
import uuid
from datetime import datetime, timezone
import base64
import cv2
import numpy as np
import mediapipe as mp
import json
from io import BytesIO
from PIL import Image

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# Create directories
MODELS_DIR = ROOT_DIR / 'models'
DATASET_DIR = ROOT_DIR / 'dataset'
MODELS_DIR.mkdir(exist_ok=True)
DATASET_DIR.mkdir(exist_ok=True)

# Sign language labels (A-Z)
LABELS = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')

# Define Models
class HandDetectionResponse(BaseModel):
    detected: bool
    landmarks: Optional[List[dict]] = None
    bbox: Optional[dict] = None

class PredictionRequest(BaseModel):
    image_data: str  # base64 encoded image

class PredictionResponse(BaseModel):
    letter: str
    confidence: float
    all_predictions: dict

class DatasetSample(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    label: str
    image_path: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class DatasetStats(BaseModel):
    total_samples: int
    samples_per_label: dict

class TrainingStatus(BaseModel):
    status: str
    accuracy: Optional[float] = None
    message: str

# MediaPipe hand detection
@api_router.post("/detect-hand")
async def detect_hand(request: PredictionRequest):
    try:
        # Decode base64 image
        image_data = request.image_data.split(',')[1] if ',' in request.image_data else request.image_data
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = hands.process(image_rgb)
        
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Get bounding box
            h, w, _ = image.shape
            x_coords = [lm.x * w for lm in hand_landmarks.landmark]
            y_coords = [lm.y * h for lm in hand_landmarks.landmark]
            
            bbox = {
                'x': int(min(x_coords)),
                'y': int(min(y_coords)),
                'width': int(max(x_coords) - min(x_coords)),
                'height': int(max(y_coords) - min(y_coords))
            }
            
            # Convert landmarks to dict
            landmarks = [
                {'x': lm.x, 'y': lm.y, 'z': lm.z}
                for lm in hand_landmarks.landmark
            ]
            
            return HandDetectionResponse(
                detected=True,
                landmarks=landmarks,
                bbox=bbox
            )
        else:
            return HandDetectionResponse(detected=False)
            
    except Exception as e:
        logger.error(f"Error in hand detection: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Simple rule-based prediction (for demo)
@api_router.post("/predict-letter", response_model=PredictionResponse)
async def predict_letter(request: PredictionRequest):
    try:
        # Decode base64 image
        image_data = request.image_data.split(',')[1] if ',' in request.image_data else request.image_data
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = hands.process(image_rgb)
        
        if results.multi_hand_landmarks:
            # For demo: Simple heuristic based on hand shape
            hand_landmarks = results.multi_hand_landmarks[0].landmark
            
            # Calculate some basic features
            thumb_tip = hand_landmarks[4]
            index_tip = hand_landmarks[8]
            middle_tip = hand_landmarks[12]
            ring_tip = hand_landmarks[16]
            pinky_tip = hand_landmarks[20]
            
            # Simple demo logic - this would be replaced by ML model
            # For now, use a pseudo-random but deterministic approach
            finger_sum = sum([thumb_tip.y, index_tip.y, middle_tip.y, ring_tip.y, pinky_tip.y])
            predicted_idx = int((finger_sum * 100) % 26)
            
            # Generate confidence scores
            confidences = {}
            for i, label in enumerate(LABELS):
                if i == predicted_idx:
                    confidences[label] = 0.85 + (np.random.random() * 0.1)
                else:
                    confidences[label] = np.random.random() * 0.3
            
            return PredictionResponse(
                letter=LABELS[predicted_idx],
                confidence=confidences[LABELS[predicted_idx]],
                all_predictions=confidences
            )
        else:
            # No hand detected, return low confidence
            confidences = {label: 0.0 for label in LABELS}
            return PredictionResponse(
                letter="?",
                confidence=0.0,
                all_predictions=confidences
            )
            
    except Exception as e:
        logger.error(f"Error in prediction: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Save dataset sample
@api_router.post("/dataset/save")
async def save_dataset_sample(label: str, request: PredictionRequest):
    try:
        if label not in LABELS:
            raise HTTPException(status_code=400, detail="Invalid label")
        
        # Create label directory
        label_dir = DATASET_DIR / label
        label_dir.mkdir(exist_ok=True)
        
        # Decode and save image
        image_data = request.image_data.split(',')[1] if ',' in request.image_data else request.image_data
        image_bytes = base64.b64decode(image_data)
        
        # Generate unique filename
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{label}_{timestamp}.jpg"
        filepath = label_dir / filename
        
        # Save image
        with open(filepath, 'wb') as f:
            f.write(image_bytes)
        
        # Save to database
        sample = DatasetSample(
            label=label,
            image_path=str(filepath)
        )
        doc = sample.model_dump()
        doc['timestamp'] = doc['timestamp'].isoformat()
        await db.dataset_samples.insert_one(doc)
        
        return {"success": True, "filename": filename}
        
    except Exception as e:
        logger.error(f"Error saving dataset sample: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Get dataset statistics
@api_router.get("/dataset/stats", response_model=DatasetStats)
async def get_dataset_stats():
    try:
        samples = await db.dataset_samples.find({}, {"_id": 0}).to_list(10000)
        
        samples_per_label = {}
        for label in LABELS:
            count = sum(1 for s in samples if s['label'] == label)
            samples_per_label[label] = count
        
        return DatasetStats(
            total_samples=len(samples),
            samples_per_label=samples_per_label
        )
        
    except Exception as e:
        logger.error(f"Error getting dataset stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Training endpoint (simplified)
@api_router.post("/train", response_model=TrainingStatus)
async def train_model():
    try:
        # Check if we have enough data
        stats = await get_dataset_stats()
        
        if stats.total_samples < 26:  # At least 1 per letter
            return TrainingStatus(
                status="insufficient_data",
                message=f"Need at least 26 samples (1 per letter). Currently have {stats.total_samples}."
            )
        
        # In a real implementation, this would trigger actual model training
        # For demo, we simulate training
        return TrainingStatus(
            status="completed",
            accuracy=0.87,
            message="Demo model training completed successfully"
        )
        
    except Exception as e:
        logger.error(f"Error in training: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/")
async def root():
    return {"message": "Sign Language Recognition API"}

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
