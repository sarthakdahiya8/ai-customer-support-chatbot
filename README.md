# 🤖 AI Customer Support Chatbot

A complete end-to-end AI chatbot solution for customer support built with **TensorFlow**, **Flask**, and **NLP**. Features intent classification, entity extraction, and a modern web interface.

## 🚀 Features

- **🧠 Intent Classification**: Advanced neural network model for understanding user queries
- **🔍 Entity Extraction**: Automatic extraction of key information (order numbers, products, amounts)
- **💬 Real-time Chat Interface**: Modern, responsive web UI with typing indicators
- **🔌 RESTful API**: Clean Flask backend with comprehensive endpoints
- **📊 High Accuracy**: 75%+ validation accuracy with expanded training dataset
- **🛡️ Production Ready**: Modular architecture with proper error handling
- **📱 Mobile Responsive**: Works seamlessly across all devices

## 🎯 Supported Intents

| Intent | Examples | Response Type |
|--------|----------|---------------|
| **Greeting** | "Hi", "Hello", "Good morning" | Welcome messages |
| **Product Info** | "What products do you offer?", "Show me catalog" | Product details |
| **Order Status** | "Track my order", "Where is my package?" | Order tracking |
| **Refunds** | "I want a refund", "Return policy" | Return assistance |
| **Shipping** | "Delivery time", "Express shipping" | Shipping options |
| **Payment** | "Payment methods", "Credit card" | Payment info |
| **Contact** | "Customer service", "Phone number" | Contact details |
| **Hours** | "Store hours", "When are you open?" | Business hours |
| **Thanks** | "Thank you", "Thanks for help" | Acknowledgments |
| **Goodbye** | "Bye", "See you later" | Farewell messages |

## 🏗️ Architecture

- **Frontend**: Modern chat interface with real-time messaging
- **Backend**: Flask API with intent classification and entity extraction
- **AI Model**: Neural network with embedding layer and dense layers for intent classification


## ⚡ Setup

### 1️⃣ Clone Repository
git clone https://github.com/sarthakdahiya8/ai-customer-support-chatbot.git
cd ai-customer-support-chatbot

### 2️⃣ Setup Environment
Create virtual environment
python -m venv venv

Activate virtual environment

Windows:
venv\Scripts\activate

macOS/Linux:
source venv/bin/activate

Install dependencies
pip install -r requirements.txt

### 3️⃣ Train the Model
python train_model.py

### 4️⃣ Run the Application
python app.py

### 5️⃣ Access the Chatbot
Open your browser and go to: [**http://localhost:5000**](http://localhost:5000)


## 📊 Model Performance

- **Training Samples:** 193
- **Validation Accuracy:** 75%
- **Response Time:** <100ms average
- **Supported Intents:** 10
- **Confidence Threshold:** 20%

### Training Metrics
- **Architecture:** Embedding + GlobalAveragePooling1D + Dense layers
- **Optimizer:** Adam (learning_rate=0.002)
- **Loss Function:** Sparse Categorical Crossentropy
- **Regularization:** Dropout + BatchNormalization


## 🛠️ Technologies Used

- **Backend:** Python, Flask, TensorFlow/Keras
- **Frontend:** HTML5, CSS3, JavaScript (ES6+)
- **NLP:** NLTK, scikit-learn
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib


## 🐛 Troubleshooting

### Common Issues

**Model not found error:**
python train_model.py # Retrain the model

**Low confidence predictions:**
- Add more training samples to `intents.json`
- Retrain with expanded dataset

**Import errors:**
pip install -r requirements.txt # Reinstall dependencies

**Built with ❤️ using TensorFlow, Flask, and modern web technologies**
