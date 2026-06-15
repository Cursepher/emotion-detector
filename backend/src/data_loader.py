"""
Data loading and preprocessing pipeline for emotion classification
Uses GoEmotions dataset with 28 emotions
"""
from datasets import load_dataset
import torch
from transformers import DistilBertTokenizer

# GoEmotions emotion list (28 emotions)
EMOTIONS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude", "grief", "joy", "love",
    "nervousness", "optimism", "pride", "realization", "relief", "remorse", "sadness",
    "surprise", "neutral"
]


class EmotionDataLoader:
    """Load and preprocess the GoEmotions dataset from Hugging Face"""
    
    def __init__(self, model_name="distilbert-base-uncased"):
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        self.emotions = EMOTIONS
        
    def load_dataset(self):
        """Load GoEmotions dataset from Hugging Face"""
        print("Loading GoEmotions dataset from Hugging Face...")
        print(f"Dataset includes {len(self.emotions)} emotions: {', '.join(self.emotions)}")
        dataset = load_dataset("google-research-datasets/go_emotions")
        return dataset
    
    def preprocess(self, texts, labels):
        """Tokenize and encode texts"""
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )
        return encodings, torch.tensor(labels)
    
    def prepare_datasets(self, batch_size=32):
        """Prepare train/validation/test datasets"""
        dataset = self.load_dataset()
        
        # GoEmotions uses multi-label format - convert to single-label by taking first emotion
        # labels field contains list of emotion indices per sample
        train_texts = list(dataset["train"]["text"])
        train_labels = [labels[0] if labels else 0 for labels in dataset["train"]["labels"]]
        
        val_texts = list(dataset["validation"]["text"])
        val_labels = [labels[0] if labels else 0 for labels in dataset["validation"]["labels"]]
        
        test_texts = list(dataset["test"]["text"])
        test_labels = [labels[0] if labels else 0 for labels in dataset["test"]["labels"]]
        
        print(f"Dataset sizes - Train: {len(train_texts)}, Val: {len(val_texts)}, Test: {len(test_texts)}")
        print(f"Emotions: {self.emotions}")
        
        train_encodings, train_labels = self.preprocess(train_texts, train_labels)
        val_encodings, val_labels = self.preprocess(val_texts, val_labels)
        test_encodings, test_labels = self.preprocess(test_texts, test_labels)
        
        return {
            "train": (train_encodings, train_labels),
            "validation": (val_encodings, val_labels),
            "test": (test_encodings, test_labels)
        }


if __name__ == "__main__":
    loader = EmotionDataLoader()
    loader.prepare_datasets()
