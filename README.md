# Emotion Agent - Full Stack AI Application

A full-stack application that identifies emotions from text using a fine-tuned DistilBERT model. Chat with the agent and get real-time emotion detection with confidence scores.

## Features

- **28 Emotion Classification**: Detects admiration, amusement, anger, annoyance, approval, caring, confusion, curiosity, desire, disappointment, disapproval, disgust, embarrassment, excitement, fear, gratitude, grief, joy, love, nervousness, optimism, pride, realization, relief, remorse, sadness, surprise, neutral
- **Fine-tuned Model**: Trained on the HuggingFace `google-research-datasets/go_emotions` dataset
- **Real-time Chat Interface**: Interactive React frontend with WebSocket support
- **Detailed Confidence Scores**: View confidence breakdown for all emotions
- **Professional UI**: Modern gradient design with smooth animations

## Architecture

```
emotion_agent/
├── backend/
│   ├── src/
│   │   ├── data_loader.py      # Dataset loading & preprocessing
│   │   ├── train.py            # Model training pipeline
│   │   └── predictor.py        # Inference engine
│   ├── models/                 # Trained model storage
│   ├── main.py                 # FastAPI server
│   └── requirements.txt
└── frontend/
    ├── src/
    │   ├── components/         # React components
    │   ├── App.jsx
    │   └── main.jsx
    ├── index.html
    ├── vite.config.js
    └── package.json
```

## Setup & Installation

### 1. Backend Setup

```bash
cd backend
pip install -r requirements.txt
```

### 2. Train the Model

```bash
cd backend
python -m src.train
```

This will:
- Download the `google-research-datasets/go_emotions` dataset from HuggingFace
- Fine-tune DistilBERT on the training set
- Evaluate on validation/test sets
- Save the model to `backend/models/emotion_classifier`

Training takes approximately 15-20 minutes depending on your hardware (uses GoEmotions dataset with 30K+ examples)

### 3. Start the Backend Server

```bash
cd backend
python main.py
```

Server runs on: `http://localhost:8000`

API endpoints:
- `POST /predict` - Classify emotion from text
- `GET /health` - Health check
- `GET /emotions` - Get available emotions

### 4. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Frontend runs on: `http://localhost:5173`

## Usage

1. Open `http://localhost:5173` in your browser
2. Type a message (e.g., "HEY", "I'm so sad", "I love this!")
3. The agent analyzes your emotion and provides:
   - Predicted emotion classification
   - Confidence score
   - Detailed reasoning for the prediction

## Model Details

**Model**: DistilBERT (distilbert-base-uncased)
- 66M parameters (lighter than BERT)
- Fine-tuned on emotion classification task

**Dataset**: google-research-datasets/go_emotions (from HuggingFace)
- 30K+ training examples
- 28 emotion classes
- Pre-split into train/validation/test

**Training Config**:
- Batch size: 16
- Learning rate: 2e-5
- Epochs: 3
- Optimizer: AdamW with linear warmup

## API Examples

### Predict Emotion

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "HEY"}'
```

Response:
```json
{
  "emotion": "joy",
  "confidence": 0.95,
  "all_scores": {
    "sadness": 0.01,
    "joy": 0.95,
    "love": 0.02,
    "anger": 0.01,
    "fear": 0.005,
    "surprise": 0.005
  }
}
```

## Troubleshooting

**Model not loading?**
- Make sure you ran `python -m src.train` first
- Check that `backend/models/emotion_classifier` directory exists

**CORS errors?**
- Backend CORS is configured to allow all origins
- Check that both services are running on the correct ports

**Out of memory?**
- Reduce batch size in `src/train.py`
- Use GPU if available (CUDA will be auto-detected)

## Future Improvements

- Real-time chat history storage
- User profiles & emotion trends
- Fine-tune on custom datasets
- Deploy with Docker
- Add more emotions (28-emotion GoEmotions dataset)
- Real-time model retraining

## License

MIT
