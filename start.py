#!/usr/bin/env python3
"""
Quick Start Script for Enhanced Predictive Keyboard
----------------------------------------------------
This script handles initial setup and launches the application
"""

import os
import sys
import subprocess
import argparse

def check_python_version():
    """Check if Python version is 3.8+"""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        print(f"   Current version: {sys.version}")
        sys.exit(1)
    print(f"✅ Python version: {sys.version.split()[0]}")

def install_dependencies():
    """Install required packages"""
    print("\n📦 Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
        print("✅ Dependencies installed")
    except subprocess.CalledProcessError:
        print("❌ Failed to install dependencies")
        print("   Please run: pip install -r requirements.txt")
        sys.exit(1)

def download_nltk_data():
    """Download required NLTK data"""
    print("\n📚 Downloading NLTK data...")
    try:
        import nltk
        packages = ['punkt', 'averaged_perceptron_tagger', 'brown', 'stopwords']
        for package in packages:
            try:
                nltk.data.find(f'tokenizers/{package}' if package == 'punkt' else 
                              f'taggers/{package}' if 'tagger' in package else 
                              f'corpora/{package}')
            except LookupError:
                print(f"   Downloading {package}...")
                nltk.download(package, quiet=True)
        print("✅ NLTK data ready")
    except ImportError:
        print("⚠️  NLTK not installed, will download on first run")

def train_initial_model(mode="wiki", quick=False):
    """Train an initial model"""
    print(f"\n🎯 Training initial {mode} model...")
    print("   This may take 5-10 minutes on first run")
    
    limit = 5000 if quick else 20000
    epochs = 3 if quick else 10
    
    try:
        from model_train import DatasetLoader, PredictiveKeyboardTrainer
        
        # Load dataset
        print(f"   Loading {limit} sentences...")
        sentences = DatasetLoader.load_sentences(mode=mode, limit=limit)
        
        # Train model
        print(f"   Training for {epochs} epochs...")
        trainer = PredictiveKeyboardTrainer(mode=mode)
        trainer.train(sentences, epochs=epochs, batch_size=128)
        
        print(f"✅ {mode.capitalize()} model trained successfully")
        return True
    except Exception as e:
        print(f"⚠️  Could not train {mode} model: {e}")
        print("   The application will start with rule-based predictions only")
        return False

def check_existing_models():
    """Check which models are already trained"""
    models = {
        'wiki': 'model_cache/wiki_bilstm_final.h5',
        'chat': 'model_cache/chat_bilstm_final.h5',
        'rule': 'model_cache/rule_based_model.pkl'
    }
    
    existing = []
    for name, path in models.items():
        if os.path.exists(path):
            existing.append(name)
    
    return existing

def start_server(debug=True, port=5000):
    """Start the Flask server"""
    print("\n🚀 Starting Enhanced Predictive Keyboard Server...")
    print(f"   Access the application at: http://localhost:{port}")
    print("   Press Ctrl+C to stop the server\n")
    print("-" * 50)
    
    try:
        from app import run_server
        run_server(debug=debug, port=port)
    except ImportError as e:
        print(f"❌ Error starting server: {e}")
        print("   Make sure all files are in the same directory")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped")

def main():
    parser = argparse.ArgumentParser(description="Enhanced Predictive Keyboard Startup")
    parser.add_argument("--skip-install", action="store_true", 
                       help="Skip dependency installation")
    parser.add_argument("--skip-train", action="store_true",
                       help="Skip initial model training")
    parser.add_argument("--quick", action="store_true",
                       help="Quick training mode (less accurate but faster)")
    parser.add_argument("--mode", choices=["wiki", "chat", "both"], default="wiki",
                       help="Which model to train initially")
    parser.add_argument("--port", type=int, default=5000,
                       help="Port to run the server on")
    parser.add_argument("--no-debug", action="store_true",
                       help="Run without debug mode")
    
    args = parser.parse_args()
    
    print("="*50)
    print("🎯 Enhanced Predictive Keyboard Setup")
    print("="*50)
    
    # Check Python version
    check_python_version()
    
    # Install dependencies
    if not args.skip_install:
        install_dependencies()
        download_nltk_data()
    
    # Check existing models
    existing_models = check_existing_models()
    if existing_models:
        print(f"\n✅ Found existing models: {', '.join(existing_models)}")
    
    # Train initial models if needed
    if not args.skip_train and not existing_models:
        print("\n📊 No existing models found. Training initial model...")
        if args.mode == "both":
            train_initial_model("wiki", quick=args.quick)
            train_initial_model("chat", quick=args.quick)
        else:
            train_initial_model(args.mode, quick=args.quick)
    elif args.skip_train:
        print("\n⚠️  Skipping model training (--skip-train flag)")
        print("   The system will use rule-based predictions only")
    
    # Start the server
    start_server(debug=not args.no_debug, port=args.port)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Setup cancelled")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
