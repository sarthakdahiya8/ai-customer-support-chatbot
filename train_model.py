#!/usr/bin/env python3
import os
import json
import numpy as np
from sklearn.model_selection import train_test_split
from utils.preprocessing import TextPreprocessor
from models.chatbot_model import ChatbotModel
import matplotlib.pyplot as plt

def train_chatbot():
    print("🚀 Starting Enhanced Chatbot Training Pipeline...")
    
    preprocessor = TextPreprocessor()
    
    print("📊 Loading intents data...")
    try:
        sentences, labels, label_list, responses = preprocessor.load_intents_data('data/intents.json')
        print(f"✅ Loaded {len(sentences)} training samples with {len(label_list)} intents")
    except FileNotFoundError:
        print("❌ Error: intents.json not found in data/ directory")
        return
    
    print("🔧 Preprocessing training data...")
    X, y = preprocessor.prepare_training_data(sentences, labels, vocab_size=800)  # Increased vocab
    
    # Smaller validation split for expanded dataset
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.12, random_state=42, stratify=y
    )
    
    print(f"📈 Training set: {len(X_train)} samples")
    print(f"📊 Validation set: {len(X_val)} samples")
    
    print("🏗️ Building enhanced neural network model...")
    model_builder = ChatbotModel(
        vocab_size=800,  # Increased
        embedding_dim=100,  # Increased
        num_classes=len(label_list),
        max_len=15
    )
    
    model = model_builder.build_model()
    print("✅ Model architecture built successfully")
    print(model.summary())
    
    print("🎯 Training model...")
    history = model_builder.train_model(
        X_train, y_train,
        X_val, y_val,
        epochs=150,  # More epochs
        batch_size=4   # Smaller batch size
    )
    
    os.makedirs('models', exist_ok=True)
    
    print("💾 Saving model and preprocessing objects...")
    model_builder.save_model('models/chatbot_model.h5')
    preprocessor.save_preprocessing_objects('models')
    
    with open('models/responses.json', 'w') as f:
        json.dump(responses, f, indent=2)
    
    # Final validation
    val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"🎉 Training completed!")
    print(f"📊 Final Validation Accuracy: {val_accuracy:.4f}")
    print(f"📉 Final Validation Loss: {val_loss:.4f}")
    
    return model_builder, preprocessor

if __name__ == "__main__":
    train_chatbot()
