#!/usr/bin/env python3
"""
Test Rule-Based Predictions
"""

from rule_based_predictive_keyboard import EnhancedPredictiveKeyboard

# Load the rule-based model
predictor = EnhancedPredictiveKeyboard()

# Try to load cached model
if predictor.load_model():
    print("✅ Rule-based model loaded successfully")
    print(f"Vocabulary size: {predictor.vocab_size}")
    print(f"Trained: {predictor.trained}")
else:
    print("❌ Could not load rule-based model")
    print("Training with default sentences...")
    default_sentences = [
        "Hello, how are you today?",
        "I would like to help you",
        "Can you please tell me more?",
        "Thank you very much for your assistance",
        "See you later my friend",
        "What time is it now?",
        "The weather is nice today",
        "Hello my friend how are you",
        "My friend is coming over",
    ] * 50
    predictor.train_from_sentences(default_sentences)

# Test predictions
test_phrases = [
    "hello my friend",
    "hello my",
    "I want to",
    "thank you",
    "how are",
]

print("\n" + "="*60)
print("Testing Rule-Based Predictions")
print("="*60)

for phrase in test_phrases:
    predictions = predictor.predict(phrase, top_k=8)
    print(f"\nInput: '{phrase}'")
    print(f"Predictions: {predictions}")
    if not predictions:
        print("  ⚠️ WARNING: No predictions returned!")
    elif all(not p for p in predictions):
        print("  ⚠️ WARNING: Empty predictions!")

print("\n" + "="*60)