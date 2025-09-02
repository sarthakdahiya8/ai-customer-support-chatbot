import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, GlobalAveragePooling1D, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np

class ChatbotModel:
    def __init__(self, vocab_size, embedding_dim=100, num_classes=10, max_len=15):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.max_len = max_len
        self.model = None
        
    def build_model(self):
        """
        Build an improved neural network architecture
        """
        self.model = Sequential([
            # Embedding layer
            Embedding(
                input_dim=self.vocab_size,
                output_dim=self.embedding_dim,
                input_length=self.max_len
            ),
            
            # Global Average Pooling
            GlobalAveragePooling1D(),
            
            # Dense layers with batch normalization
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.4),
            
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(32, activation='relu'),
            Dropout(0.2),
            
            # Output layer
            Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model with improved settings
        self.model.compile(
            optimizer=Adam(learning_rate=0.002),  # Slightly higher learning rate
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train_model(self, X_train, y_train, X_val=None, y_val=None, epochs=150, batch_size=4):
        """
        Train the model with improved callbacks
        """
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=25,  # Increased patience
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.3,  # More aggressive learning rate reduction
                patience=8,
                min_lr=0.00001
            )
        ]
        
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        
        history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def save_model(self, filepath='models/chatbot_model.h5'):
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='models/chatbot_model.h5'):
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
    
    def predict_intent(self, processed_input, label_encoder):
        prediction = self.model.predict(processed_input, verbose=0)
        predicted_class = np.argmax(prediction, axis=1)[0]
        confidence = np.max(prediction)
        
        intent = label_encoder.inverse_transform([predicted_class])[0]
        
        return intent, confidence
