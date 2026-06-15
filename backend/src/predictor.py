"""
Inference module for emotion prediction
Loads trained model and performs predictions on GoEmotions dataset
"""
import torch
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer
import numpy as np
from .data_loader import EMOTIONS


class EmotionPredictor:
    """Load trained emotion model and generate predictions with reasoning"""
    
    def __init__(self, model_path="models/emotion_classifier"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DistilBertForSequenceClassification.from_pretrained(model_path).to(self.device)
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_path)
        self.emotions = EMOTIONS
        self.model.eval()
    
    def predict(self, text):
        """
        Predict emotion for given text
        
        Args:
            text: Input text to classify
            
        Returns:
            {
                "emotion": str,
                "confidence": float,
                "reasoning": str,
                "all_scores": dict with all emotion scores
            }
        """
        # Tokenize input
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )
        
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            logits = outputs.logits
        
        # Get probabilities
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
        
        # Get predicted emotion
        predicted_idx = np.argmax(probabilities)
        predicted_emotion = self.emotions[predicted_idx]
        confidence = float(probabilities[predicted_idx])
        
        # Create scores dict
        all_scores = {
            emotion: float(score) 
            for emotion, score in zip(self.emotions, probabilities)
        }
        
        # Generate reasoning
        reasoning = self.generate_reasoning(text, predicted_emotion, confidence, all_scores)
        
        return {
            "emotion": predicted_emotion,
            "confidence": confidence,
            "reasoning": reasoning,
            "all_scores": all_scores
        }
    
    def generate_reasoning(self, text, emotion, confidence, scores):
        """Generate human-readable reasoning for the emotion prediction"""
        # Get top 3 emotions
        top_3_idx = np.argsort(list(scores.values()))[-3:][::-1]
        top_3_emotions = [self.emotions[i] for i in top_3_idx]
        top_3_scores = [scores[self.emotions[i]] for i in top_3_idx]
        
        # Analyze text characteristics
        text_length = len(text)
        has_caps = any(c.isupper() for c in text)
        has_exclamation = "!" in text
        has_question = "?" in text
        has_punctuation = any(p in text for p in "!?...")
        
        # Build reasoning
        reasoning_parts = []
        reasoning_parts.append(f"Text indicates {emotion} ({confidence:.1%} confidence)")
        
        # Add text analysis
        if has_exclamation:
            reasoning_parts.append("Contains exclamation marks suggesting intensity")
        if has_question:
            reasoning_parts.append("Contains question marks suggesting inquiry")
        if has_caps:
            reasoning_parts.append("Contains capitalization suggesting emphasis")
        if text_length < 5:
            reasoning_parts.append(f"Short text ({text_length} chars) - limited context")
        elif text_length > 100:
            reasoning_parts.append(f"Longer text ({text_length} chars) - substantive content")
        
        # Add alternatives
        reasoning_parts.append(f"Other likely emotions: {', '.join(top_3_emotions[1:])}")
        
        return " | ".join(reasoning_parts)


if __name__ == "__main__":
    predictor = EmotionPredictor()
    
    test_texts = [
        "HEY",
        "I'm so sad",
        "I love this!",
        "This makes me angry",
        "I'm terrified"
    ]
    
    for text in test_texts:
        result = predictor.predict(text)
        print(f"\nText: '{text}'")
        print(f"Emotion: {result['emotion']} ({result['confidence']:.2%})")
        print(f"Reasoning: {result['reasoning']}")
