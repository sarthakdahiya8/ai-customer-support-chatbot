import json
import numpy as np
import re
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4')

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.tokenizer = None
        self.label_encoder = None
        self.max_len = 15  # Reduced from 20
        
    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = ' '.join(text.split())
        return text
    
    def lemmatize_text(self, text):
        tokens = word_tokenize(text)
        lemmatized = [self.lemmatizer.lemmatize(token) for token in tokens]
        return ' '.join(lemmatized)
    
    def preprocess_text(self, text):
        cleaned = self.clean_text(text)
        lemmatized = self.lemmatize_text(cleaned)
        return lemmatized
    
    def load_intents_data(self, intents_file):
        with open(intents_file, 'r') as file:
            intents = json.load(file)
        
        training_sentences = []
        training_labels = []
        labels = []
        responses = {}
        
        for intent in intents['intents']:
            responses[intent['tag']] = intent['responses']
            
            for pattern in intent['patterns']:
                processed_pattern = self.preprocess_text(pattern)
                training_sentences.append(processed_pattern)
                training_labels.append(intent['tag'])
                
            if intent['tag'] not in labels:
                labels.append(intent['tag'])
        
        return training_sentences, training_labels, labels, responses
    
    def prepare_training_data(self, sentences, labels, vocab_size=800):
        # Initialize tokenizer
        self.tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
        self.tokenizer.fit_on_texts(sentences)
        
        # Convert text to sequences
        sequences = self.tokenizer.texts_to_sequences(sentences)
        padded_sequences = pad_sequences(sequences, maxlen=self.max_len, padding='post')
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        encoded_labels = self.label_encoder.fit_transform(labels)
        
        return padded_sequences, encoded_labels
    
    def save_preprocessing_objects(self, save_dir='models'):
        os.makedirs(save_dir, exist_ok=True)
        
        with open(f'{save_dir}/tokenizer.pkl', 'wb') as f:
            pickle.dump(self.tokenizer, f)
        
        with open(f'{save_dir}/label_encoder.pkl', 'wb') as f:
            pickle.dump(self.label_encoder, f)
    
    def load_preprocessing_objects(self, save_dir='models'):
        with open(f'{save_dir}/tokenizer.pkl', 'rb') as f:
            self.tokenizer = pickle.load(f)
        
        with open(f'{save_dir}/label_encoder.pkl', 'rb') as f:
            self.label_encoder = pickle.load(f)
    
    def preprocess_input(self, text):
        processed_text = self.preprocess_text(text)
        sequence = self.tokenizer.texts_to_sequences([processed_text])
        padded_sequence = pad_sequences(sequence, maxlen=self.max_len, padding='post')
        return padded_sequence
