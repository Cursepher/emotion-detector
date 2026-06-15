"""
Training script for emotion classification model
Fine-tunes DistilBERT on the GoEmotions dataset with 27 emotions
"""
import torch
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import AdamW
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np
from .data_loader import EmotionDataLoader, EMOTIONS
import json

class EmotionModelTrainer:
    def __init__(self, model_name="distilbert-base-uncased", num_epochs=3, batch_size=16, learning_rate=2e-5):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        self.model_name = model_name
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        
        self.model = DistilBertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=28  # 28 emotions in GoEmotions
        ).to(self.device)
        
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        self.data_loader = EmotionDataLoader(model_name)
        self.emotions = EMOTIONS
        
    def prepare_dataloaders(self):
        """Prepare PyTorch DataLoaders"""
        datasets = self.data_loader.prepare_datasets()
        
        train_encodings, train_labels = datasets["train"]
        val_encodings, val_labels = datasets["validation"]
        test_encodings, test_labels = datasets["test"]
        
        # Create TensorDatasets
        train_dataset = TensorDataset(
            train_encodings["input_ids"],
            train_encodings["attention_mask"],
            train_labels
        )
        val_dataset = TensorDataset(
            val_encodings["input_ids"],
            val_encodings["attention_mask"],
            val_labels
        )
        test_dataset = TensorDataset(
            test_encodings["input_ids"],
            test_encodings["attention_mask"],
            test_labels
        )
        
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size)
        
        return train_loader, val_loader, test_loader
    
    def train_epoch(self, train_loader, optimizer, scheduler):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        for batch_idx, (input_ids, attention_mask, labels) in enumerate(train_loader):
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            labels = labels.to(self.device)
            
            optimizer.zero_grad()
            
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            total_loss += loss.item()
            
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            if (batch_idx + 1) % 100 == 0:
                print(f"  Batch {batch_idx + 1}, Loss: {loss.item():.4f}")
        
        return total_loss / len(train_loader)
    
    def evaluate(self, data_loader):
        """Evaluate model on a dataset"""
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for input_ids, attention_mask, labels in data_loader:
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.numpy())
        
        accuracy = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds, average="weighted")
        recall = recall_score(all_labels, all_preds, average="weighted")
        f1 = f1_score(all_labels, all_preds, average="weighted")
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    
    def train(self):
        """Full training loop"""
        train_loader, val_loader, test_loader = self.prepare_dataloaders()
        
        optimizer = AdamW(self.model.parameters(), lr=self.learning_rate)
        total_steps = len(train_loader) * self.num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,
            num_training_steps=total_steps
        )
        
        best_val_f1 = 0
        
        print(f"\nTraining for {self.num_epochs} epochs...")
        
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.num_epochs}")
            
            # Training
            train_loss = self.train_epoch(train_loader, optimizer, scheduler)
            print(f"Average training loss: {train_loss:.4f}")
            
            # Validation
            val_metrics = self.evaluate(val_loader)
            print(f"Validation - Accuracy: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1']:.4f}")
            
            # Save best model
            if val_metrics['f1'] > best_val_f1:
                best_val_f1 = val_metrics['f1']
                self.save_model()
                print("Model saved!")
        
        # Final test evaluation
        print("\nFinal Test Evaluation...")
        test_metrics = self.evaluate(test_loader)
        print(f"Test - Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Test - Precision: {test_metrics['precision']:.4f}")
        print(f"Test - Recall: {test_metrics['recall']:.4f}")
        print(f"Test - F1: {test_metrics['f1']:.4f}")
        
        return test_metrics
    
    def save_model(self):
        """Save trained model and tokenizer"""
        model_path = "models/emotion_classifier"
        self.model.save_pretrained(model_path)
        self.tokenizer.save_pretrained(model_path)
        print(f"Model saved to {model_path}")


if __name__ == "__main__":
    trainer = EmotionModelTrainer(
        num_epochs=3,
        batch_size=16,
        learning_rate=2e-5
    )
    trainer.train()
