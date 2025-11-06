#!/usr/bin/env python3
"""
Enhanced Predictive Keyboard Flask Application
-----------------------------------------------
Features:
- Real-time predictions with debouncing
- Model caching for fast response
- Hybrid prediction (ML + Rule-based fallback)
- WebSocket support for instant predictions
"""

import os
import sys
import uuid
import pickle
import threading
import time
import json
from flask import Flask, request, jsonify, render_template, make_response
from flask_cors import CORS
import numpy as np

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import our improved modules
from model_train import (
    DatasetLoader, PredictiveKeyboardTrainer, 
    evaluate_model
)
from rule_based_predictive_keyboard import EnhancedPredictiveKeyboard

# Reduce TensorFlow logging
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

# Initialize Flask app
app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)  # Enable CORS for all routes

# Global model storage
MODELS = {
    "ml": {
        "wiki": None,  # (model, tokenizer, meta)
        "chat": None
    },
    "rule": None  # Rule-based predictor
}

# Chat storage (user_id -> messages)
CHAT_STORE = {}

# Cache for predictions (for speed)
PREDICTION_CACHE = {}
CACHE_MAX_SIZE = 1000

class PredictionService:
    """Service for handling predictions with caching and fallback"""
    
    @staticmethod
    def initialize_models():
        """Initialize all models on startup"""
        global MODELS
        
        # Initialize rule-based model
        print("Initializing rule-based model...")
        rule_predictor = EnhancedPredictiveKeyboard()
        
        # Try to load cached rule model or train on default data
        if not rule_predictor.load_model():
            # Load some training data
            try:
                sentences = DatasetLoader.load_sentences(mode="chat", limit=5000)
                rule_predictor.train_from_sentences(sentences[:2000])
            except:
                # Use fallback sentences
                default_sentences = [
                    "Hello, how are you today?",
                    "I would like to help you",
                    "Can you please tell me more?",
                    "Thank you very much",
                    "See you later",
                    "What time is it?",
                    "The weather is nice today",
                ] * 20
                rule_predictor.train_from_sentences(default_sentences)
        
        MODELS["rule"] = rule_predictor
        print("Rule-based model initialized")
        
        # Try to load ML models
        for mode in ["wiki", "chat"]:
            try:
                model, tokenizer, meta = PredictiveKeyboardTrainer.load_model(mode)
                MODELS["ml"][mode] = (model, tokenizer, meta)
                print(f"ML model '{mode}' loaded successfully")
            except Exception as e:
                print(f"ML model '{mode}' not found: {e}")
    
    @staticmethod
    def get_predictions(text, mode="hybrid", ml_mode="wiki", top_k=5):
        """
        Get predictions with caching and fallback
        
        Args:
            text: Input text
            mode: "ml", "rule", or "hybrid"
            ml_mode: "wiki" or "chat" for ML models
            top_k: Number of predictions to return
        """
        
        # Check cache
        cache_key = f"{text}_{mode}_{ml_mode}_{top_k}"
        if cache_key in PREDICTION_CACHE:
            return PREDICTION_CACHE[cache_key]
        
        predictions = []
        
        if mode == "ml" or mode == "hybrid":
            # Try ML prediction
            if MODELS["ml"][ml_mode] is not None:
                try:
                    model, tokenizer, meta = MODELS["ml"][ml_mode]
                    ml_preds = PredictiveKeyboardTrainer.predict_next_words(
                        text, model, tokenizer, 
                        meta["max_seq_len"], top_k=top_k
                    )
                    
                    # Convert to list of words with confidence
                    predictions = [(word, prob) for word, prob in ml_preds]
                    
                    # In hybrid mode, add rule-based if ML confidence is low
                    if mode == "hybrid":
                        if not predictions or predictions[0][1] < 0.3:
                            rule_preds = MODELS["rule"].predict(text, top_k=top_k)
                            
                            # Merge unique predictions
                            existing_words = {p[0] for p in predictions}
                            for word in rule_preds:
                                if word not in existing_words:
                                    predictions.append((word, 0.1))  # Low confidence
                            
                except Exception as e:
                    print(f"ML prediction error: {e}")
                    if mode == "hybrid":
                        # Fall back to rule-based
                        predictions = [(w, 0.1) for w in MODELS["rule"].predict(text, top_k=top_k)]
        
        if mode == "rule" or (not predictions and mode == "hybrid"):
            # Use rule-based prediction
            rule_preds = MODELS["rule"].predict(text, top_k=top_k)
            predictions = [(w, 0.1) for w in rule_preds]
        
        # Extract just the words for simpler response
        result = [word for word, _ in predictions[:top_k]]
        
        # Cache the result
        if len(PREDICTION_CACHE) < CACHE_MAX_SIZE:
            PREDICTION_CACHE[cache_key] = result
        
        return result

# Initialize models on startup
@app.before_request
def ensure_models_loaded():
    """Ensure models are loaded before first request"""
    if MODELS["rule"] is None:
        PredictionService.initialize_models()

# Helper function for user session management
def get_or_create_user_id():
    """Get user ID from cookie or create new one"""
    user_id = request.cookies.get("user_id")
    if not user_id:
        user_id = str(uuid.uuid4())
    if user_id not in CHAT_STORE:
        CHAT_STORE[user_id] = []
    return user_id

# Routes
@app.route("/")
def index():
    """Serve the main page"""
    resp = make_response(render_template("index.html"))
    user_id = get_or_create_user_id()
    resp.set_cookie("user_id", user_id, max_age=60*60*24*30)
    return resp

@app.route("/predict", methods=["POST"])
def predict():
    """
    Get predictions for input text
    
    Request body:
    {
        "text": "input text",
        "mode": "ml" | "rule" | "hybrid",
        "ml_mode": "wiki" | "chat",
        "k": 5
    }
    """
    
    data = request.get_json() or {}
    text = data.get("text", "")
    mode = data.get("mode", "hybrid")
    ml_mode = data.get("ml_mode", "wiki")
    k = int(data.get("k", 5))
    
    # Get predictions
    suggestions = PredictionService.get_predictions(
        text, mode=mode, ml_mode=ml_mode, top_k=k
    )
    
    return jsonify({
        "suggestions": suggestions,
        "mode": mode,
        "cached": f"{text}_{mode}_{ml_mode}_{k}" in PREDICTION_CACHE
    })

@app.route("/train", methods=["POST"])
def train():
    """
    Start training in background
    
    Request body:
    {
        "mode": "wiki" | "chat",
        "limit": 20000,
        "epochs": 10,
        "batch_size": 128
    }
    """
    
    data = request.get_json() or {}
    mode = data.get("mode", "wiki")
    limit = int(data.get("limit", 20000))
    epochs = int(data.get("epochs", 10))
    batch_size = int(data.get("batch_size", 128))
    
    def train_in_background():
        """Background training function"""
        try:
            print(f"Starting training: mode={mode}, limit={limit}, epochs={epochs}")
            
            # Load dataset
            sentences = DatasetLoader.load_sentences(mode=mode, limit=limit)
            
            # Train model
            trainer = PredictiveKeyboardTrainer(mode=mode)
            trainer.train(sentences, epochs=epochs, batch_size=batch_size)
            
            # Reload the model into memory
            model, tokenizer, meta = PredictiveKeyboardTrainer.load_model(mode)
            MODELS["ml"][mode] = (model, tokenizer, meta)
            
            # Clear prediction cache
            PREDICTION_CACHE.clear()
            
            print(f"Training completed for mode={mode}")
            
        except Exception as e:
            print(f"Training error: {e}")
    
    # Start training in background thread
    thread = threading.Thread(target=train_in_background, daemon=True)
    thread.start()
    
    return jsonify({
        "status": "started",
        "mode": mode,
        "message": f"Training started with {limit} sentences for {epochs} epochs"
    })

@app.route("/evaluate", methods=["POST"])
def evaluate():
    """
    Evaluate model performance
    
    Request body:
    {
        "mode": "wiki" | "chat",
        "sample_size": 1000
    }
    """
    
    data = request.get_json() or {}
    mode = data.get("mode", "wiki")
    sample_size = int(data.get("sample_size", 1000))
    
    try:
        # Check if model exists
        if MODELS["ml"][mode] is None:
            return jsonify({"error": f"Model '{mode}' not loaded"}), 404
        
        model, tokenizer, meta = MODELS["ml"][mode]
        
        # Load test sentences
        sentences = DatasetLoader.load_sentences(mode=mode, limit=sample_size + 1000)
        test_sentences = sentences[-sample_size:]  # Use last sentences for testing
        
        # Evaluate
        metrics = evaluate_model(
            model, tokenizer, test_sentences,
            meta["max_seq_len"], sample_size=min(sample_size, 1000)
        )
        
        # Format metrics for display
        formatted_metrics = {
            "Top-1 Accuracy": f"{metrics.get('top_1_acc', 0) * 100:.2f}%",
            "Top-5 Accuracy": f"{metrics.get('top_5_acc', 0) * 100:.2f}%",
            "Perplexity": f"{metrics.get('perplexity', 0):.2f}"
        }
        
        return jsonify({"metrics": formatted_metrics})
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/chat/history", methods=["GET"])
def get_chat_history():
    """Get chat history for current user"""
    user_id = get_or_create_user_id()
    return jsonify({"history": CHAT_STORE.get(user_id, [])})

@app.route("/chat/send", methods=["POST"])
def send_message():
    """Send a chat message"""
    
    data = request.get_json() or {}
    text = data.get("text", "").strip()
    
    if not text:
        return jsonify({"error": "Empty message"}), 400
    
    user_id = get_or_create_user_id()
    
    # Add message to history
    message = {
        "from": "user",
        "text": text,
        "timestamp": time.time()
    }
    
    CHAT_STORE[user_id].append(message)
    
    return jsonify({"success": True, "message": message})

@app.route("/chat/clear", methods=["POST"])
def clear_chat():
    """Clear chat history"""
    user_id = get_or_create_user_id()
    CHAT_STORE[user_id] = []
    return jsonify({"success": True})

@app.route("/status", methods=["GET"])
def get_status():
    """Get application status"""
    
    status = {
        "models_loaded": {
            "rule": MODELS["rule"] is not None,
            "ml_wiki": MODELS["ml"]["wiki"] is not None,
            "ml_chat": MODELS["ml"]["chat"] is not None
        },
        "cache_size": len(PREDICTION_CACHE),
        "active_users": len(CHAT_STORE)
    }
    
    return jsonify(status)

@app.route("/cache/clear", methods=["POST"])
def clear_cache():
    """Clear prediction cache"""
    PREDICTION_CACHE.clear()
    return jsonify({"success": True, "message": "Cache cleared"})

# Error handlers
@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({"error": "Internal server error"}), 500

def run_server(debug=False, host="127.0.0.1", port=5000):
    """Run the Flask server"""
    
    print("="*50)
    print("Enhanced Predictive Keyboard Server")
    print("="*50)
    print(f"Starting server on http://{host}:{port}")
    print("Initializing models...")
    
    # Initialize models before starting
    PredictionService.initialize_models()
    
    print("\nServer ready!")
    print("Available endpoints:")
    print("  GET  /                 - Main interface")
    print("  POST /predict          - Get predictions")
    print("  POST /train            - Start training")
    print("  POST /evaluate         - Evaluate model")
    print("  GET  /status           - System status")
    print("-"*50)
    
    app.run(debug=debug, host=host, port=port)

if __name__ == "__main__":
    run_server(debug=True)
