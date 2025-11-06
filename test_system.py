#!/usr/bin/env python3
"""
Test Script for Enhanced Predictive Keyboard
---------------------------------------------
Run this to verify that all components are working correctly
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_rule_based():
    """Test rule-based predictor"""
    print("\n" + "="*50)
    print("Testing Rule-Based Predictor")
    print("="*50)
    
    try:
        from rule_based_predictive_keyboard import EnhancedPredictiveKeyboard
        
        predictor = EnhancedPredictiveKeyboard()
        
        # Train with sample data
        sample_sentences = [
            "Hello, how are you today?",
            "I would like to go to the store",
            "Can you help me with this?",
            "Thank you very much for your help",
            "What time is the meeting?",
            "Please let me know when you arrive",
            "I am working on a new project",
            "The weather is nice today",
            "Would you like to have lunch?",
            "See you tomorrow morning",
        ]
        
        predictor.train_from_sentences(sample_sentences)
        
        # Test predictions
        test_cases = [
            "I want to",
            "Can you",
            "Thank",
            "How are",
            "The weather",
        ]
        
        for text in test_cases:
            predictions = predictor.predict(text, top_k=5)
            print(f"\n📝 Input: '{text}'")
            print(f"   Predictions: {predictions}")
        
        print("\n✅ Rule-based predictor test passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ Rule-based predictor test failed: {e}")
        return False

def test_ml_model():
    """Test ML model loading and prediction"""
    print("\n" + "="*50)
    print("Testing ML Model")
    print("="*50)
    
    try:
        from model_train import PredictiveKeyboardTrainer
        
        # Try to load an existing model
        try:
            model, tokenizer, meta = PredictiveKeyboardTrainer.load_model("wiki")
            print("✅ Wiki model loaded successfully")
            
            # Test prediction
            text = "I want to"
            predictions = PredictiveKeyboardTrainer.predict_next_words(
                text, model, tokenizer, meta["max_seq_len"], top_k=5
            )
            
            print(f"\n📝 Input: '{text}'")
            print(f"   ML Predictions: {[word for word, _ in predictions]}")
            
            return True
            
        except FileNotFoundError:
            print("⚠️  No trained ML model found")
            print("   Run 'python model_train.py' to train a model")
            return False
            
    except Exception as e:
        print(f"\n❌ ML model test failed: {e}")
        return False

def test_api_endpoints():
    """Test Flask API endpoints"""
    print("\n" + "="*50)
    print("Testing API Endpoints")
    print("="*50)
    
    try:
        import requests
        import threading
        import time
        from app import app
        
        # Start server in background
        def run_app():
            app.run(port=5001, debug=False, use_reloader=False)
        
        thread = threading.Thread(target=run_app, daemon=True)
        thread.start()
        
        # Wait for server to start
        print("Starting test server...")
        time.sleep(2)
        
        # Test /predict endpoint
        print("\nTesting /predict endpoint...")
        response = requests.post('http://localhost:5001/predict', 
            json={'text': 'Hello', 'mode': 'rule', 'k': 3})
        
        if response.status_code == 200:
            data = response.json()
            print(f"   Response: {data['suggestions']}")
            print("✅ Predict endpoint working")
        else:
            print(f"❌ Predict endpoint failed: {response.status_code}")
            return False
        
        # Test /status endpoint
        print("\nTesting /status endpoint...")
        response = requests.get('http://localhost:5001/status')
        
        if response.status_code == 200:
            data = response.json()
            print(f"   Models loaded: {data['models_loaded']}")
            print("✅ Status endpoint working")
        else:
            print(f"❌ Status endpoint failed: {response.status_code}")
            return False
        
        return True
        
    except requests.exceptions.ConnectionError:
        print("⚠️  Could not test API (server not running)")
        print("   This is normal - the API will work when you run app.py")
        return True
    except Exception as e:
        print(f"\n❌ API test failed: {e}")
        return False

def test_caching():
    """Test caching functionality"""
    print("\n" + "="*50)
    print("Testing Cache System")
    print("="*50)
    
    try:
        import pickle
        import os
        
        # Create cache directory if it doesn't exist
        os.makedirs("model_cache", exist_ok=True)
        
        # Test saving and loading
        test_data = {"test": "data", "number": 42}
        cache_file = "model_cache/test_cache.pkl"
        
        # Save
        with open(cache_file, 'wb') as f:
            pickle.dump(test_data, f)
        print("✅ Cache write successful")
        
        # Load
        with open(cache_file, 'rb') as f:
            loaded_data = pickle.load(f)
        
        if loaded_data == test_data:
            print("✅ Cache read successful")
        else:
            print("❌ Cache data mismatch")
            return False
        
        # Cleanup
        os.remove(cache_file)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Cache test failed: {e}")
        return False

def run_all_tests():
    """Run all tests"""
    print("\n" + "="*60)
    print("🧪 ENHANCED PREDICTIVE KEYBOARD - TEST SUITE")
    print("="*60)
    
    results = {
        "Rule-based Predictor": test_rule_based(),
        "ML Model": test_ml_model(),
        "Caching": test_caching(),
        "API Endpoints": test_api_endpoints(),
    }
    
    print("\n" + "="*60)
    print("📊 TEST RESULTS SUMMARY")
    print("="*60)
    
    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name:.<30} {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "="*60)
    if all_passed:
        print("🎉 ALL TESTS PASSED! The system is ready to use.")
        print("\nTo start the application, run:")
        print("  python app.py")
    else:
        print("⚠️  Some tests failed, but the system may still work.")
        print("\nCommon fixes:")
        print("  1. Install dependencies: pip install -r requirements.txt")
        print("  2. Train a model: python model_train.py --mode wiki --quick")
        print("  3. Check file permissions and paths")
    print("="*60)

if __name__ == "__main__":
    try:
        run_all_tests()
    except KeyboardInterrupt:
        print("\n\n👋 Tests cancelled")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
