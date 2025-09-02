#!/usr/bin/env python3
"""
Flask Backend API for AI Customer Support Chatbot
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import json
import random
import re
import os
from utils.preprocessing import TextPreprocessor
from models.chatbot_model import ChatbotModel
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

class ChatbotAPI:
    """
    Main chatbot API class
    """
    
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.model = ChatbotModel(vocab_size=800)  # Updated to match training
        self.responses = {}
        self.is_loaded = False
        self.load_model_and_data()
    
    def load_model_and_data(self):
        """
        Load trained model and preprocessing objects
        """
        try:
            # Load preprocessing objects
            self.preprocessor.load_preprocessing_objects('models')
            
            # Load model
            self.model.load_model('models/chatbot_model.h5')
            
            # Load responses
            with open('models/responses.json', 'r') as f:
                self.responses = json.load(f)
            
            self.is_loaded = True
            logger.info("✅ Model and data loaded successfully")
            
        except Exception as e:
            logger.error(f"❌ Error loading model: {str(e)}")
            logger.info("🔧 Please run 'python train_model.py' first to train the model")
            self.is_loaded = False
    
    def extract_entities(self, text, intent):
        """
        Simple entity extraction based on patterns
        """
        entities = {}
        
        # Order number extraction
        if intent in ['order_status', 'refund']:
            order_pattern = r'#?([A-Z0-9]{6,12})'
            order_match = re.search(order_pattern, text.upper())
            if order_match:
                entities['order_number'] = order_match.group(1)
        
        # Product name extraction
        if intent == 'product_info':
            product_keywords = ['phone', 'laptop', 'book', 'shirt', 'dress', 'shoes']
            for keyword in product_keywords:
                if keyword in text.lower():
                    entities['product'] = keyword
                    break
        
        # Amount extraction for refunds
        if intent == 'refund':
            amount_pattern = r'\$(\d+(?:\.\d{2})?)'
            amount_match = re.search(amount_pattern, text)
            if amount_match:
                entities['amount'] = amount_match.group(1)
        
        return entities
    
    def get_response(self, intent, entities=None, confidence=0.0):
        """
        Generate appropriate response based on intent and entities
        """
        if not self.is_loaded:
            return "I'm sorry, but I'm currently not available. Please try again later."
        
        # Lowered confidence threshold to 0.2 for better performance
        if confidence < 0.2:
            return "I'm not sure I understand. Could you please rephrase your question?"
        
        # Get base response
        if intent in self.responses:
            base_response = random.choice(self.responses[intent])
        else:
            base_response = "I understand you're asking about something, but I'm not sure how to help with that specifically."
        
        # Customize response based on entities
        if entities:
            if 'order_number' in entities:
                base_response += f" I see you mentioned order #{entities['order_number']}."
            if 'product' in entities:
                base_response += f" You're asking about {entities['product']}."
            if 'amount' in entities:
                base_response += f" I note the amount of ${entities['amount']}."
        
        return base_response
    
    def predict(self, user_message):
        """
        Main prediction function
        """
        if not self.is_loaded:
            return {
                'intent': 'error',
                'confidence': 0.0,
                'entities': {},
                'response': "I'm sorry, but I'm currently not available. Please try again later."
            }
        
        try:
            # Preprocess input
            processed_input = self.preprocessor.preprocess_input(user_message)
            
            # Predict intent
            intent, confidence = self.model.predict_intent(
                processed_input, 
                self.preprocessor.label_encoder
            )
            
            # Extract entities
            entities = self.extract_entities(user_message, intent)
            
            # Generate response
            response = self.get_response(intent, entities, confidence)
            
            return {
                'intent': intent,
                'confidence': float(confidence),
                'entities': entities,
                'response': response
            }
            
        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            return {
                'intent': 'error',
                'confidence': 0.0,
                'entities': {},
                'response': "I apologize, but I encountered an error. Please try again."
            }

# Initialize chatbot
chatbot = ChatbotAPI()

@app.route('/')
def home():
    """
    Serve the chat interface
    """
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Main prediction endpoint
    """
    try:
        data = request.get_json()
        
        if not data or 'message' not in data:
            return jsonify({'error': 'No message provided'}), 400
        
        user_message = data['message'].strip()
        
        if not user_message:
            return jsonify({'error': 'Empty message'}), 400
        
        # Get prediction
        result = chatbot.predict(user_message)
        
        logger.info(f"User: {user_message}")
        logger.info(f"Intent: {result['intent']} (confidence: {result['confidence']:.3f})")
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"API error: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint
    """
    return jsonify({
        'status': 'healthy',
        'model_loaded': chatbot.is_loaded
    })

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Check if model exists
    if not os.path.exists('models/chatbot_model.h5'):
        print("⚠️  Model not found! Please run 'python train_model.py' first.")
    
    print("🚀 Starting AI Customer Support Chatbot API...")
    print("📱 Chat interface available at: http://localhost:5000")
    print("🔗 API endpoint: http://localhost:5000/predict")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
