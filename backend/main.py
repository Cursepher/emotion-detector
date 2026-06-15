"""
FastAPI backend for emotion classification
"""

import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.predictor import EmotionPredictor

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Emotion Classifier API",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model at startup
try:
    predictor = EmotionPredictor(model_path="models/emotion_classifier")
    logger.info("Model loaded successfully")
except Exception:
    logger.exception("Failed to load model")
    predictor = None


class TextInput(BaseModel):
    text: str


class EmotionResponse(BaseModel):
    emotion: str
    confidence: float
    reasoning: str
    all_scores: dict


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "ok",
        "model_loaded": predictor is not None
    }


@app.post("/predict", response_model=EmotionResponse)
async def predict_emotion(input_data: TextInput):
    """
    Predict emotion from text.

    Example:
    {
        "text": "I'm so excited!"
    }
    """

    if predictor is None:
        raise HTTPException(
            status_code=500,
            detail="Model not loaded"
        )

    if not input_data.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty"
        )

    try:
        result = predictor.predict(input_data.text)

        # Validate expected response shape
        required_fields = {
            "emotion",
            "confidence",
            "reasoning",
            "all_scores"
        }

        missing = required_fields - set(result.keys())

        if missing:
            raise HTTPException(
                status_code=500,
                detail=f"Predictor returned invalid response. Missing fields: {list(missing)}"
            )

        return result

    except HTTPException:
        raise

    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )


@app.get("/emotions")
async def get_emotions():
    """Get list of available emotions"""

    if predictor is None:
        raise HTTPException(
            status_code=500,
            detail="Model not loaded"
        )

    return {
        "emotions": predictor.emotions
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )