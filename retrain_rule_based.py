#!/usr/bin/env python3
"""
Retrain Rule-Based Model with Proper Data
"""

from rule_based_predictive_keyboard import EnhancedPredictiveKeyboard
import os

# Delete old cache if exists
cache_file = "cache/rule_based_model.pkl"
if os.path.exists(cache_file):
    print(f"Removing old cache: {cache_file}")
    os.remove(cache_file)

# Create new predictor
print("Creating new rule-based predictor...")
predictor = EnhancedPredictiveKeyboard()

# Training sentences - mix of formal and casual
training_sentences = [
    # Greetings
    "Hello, how are you today?",
    "Hi there, nice to meet you!",
    "Good morning, hope you're doing well.",
    "Hey, what's up my friend?",
    "Hello my friend, how have you been?",
    
    # Common phrases
    "I want to go to the store.",
    "I want to eat something delicious.",
    "I want to see you soon.",
    "I want to help you with this.",
    "I want to learn something new.",
    
    # Questions
    "Can you help me with this?",
    "Can you please tell me more?",
    "Can you come over later?",
    "Could you send me the document?",
    "Would you like to have lunch?",
    
    # Responses
    "Thank you very much for your help.",
    "Thank you so much, I appreciate it.",
    "Thanks for letting me know.",
    "I appreciate your patience.",
    "That sounds great to me.",
    
    # Work/formal
    "Please let me know when you arrive.",
    "I am working on the project now.",
    "The meeting is scheduled for tomorrow.",
    "I will send you the updated information.",
    "Let me think about it.",
    
    # Casual conversation
    "See you later my friend.",
    "Talk to you soon!",
    "Have a great day ahead.",
    "What time works best for you?",
    "That would be fun, let's do it!",
    
    # Time/schedule
    "What time is it now?",
    "What time is the meeting?",
    "When are you available?",
    "I'll be there in ten minutes.",
    "See you at five o'clock.",
    
    # Weather/small talk
    "The weather is nice today.",
    "It's a beautiful day outside.",
    "The weather forecast looks good.",
    "It might rain later today.",
    "The sun is shining brightly.",
    
    # Emotions/states
    "I am feeling good today.",
    "I'm so happy to hear that.",
    "That makes me very happy.",
    "I'm looking forward to it.",
    "I'm excited about this opportunity.",
    
    # Plans
    "I need to finish this work.",
    "I have to go now.",
    "I should get back to work.",
    "I'm planning to visit soon.",
    "We should meet up sometime.",
    
    # My friend phrases
    "My friend is coming over tonight.",
    "My friend told me about it.",
    "My friend and I went there.",
    "Hello my friend, good to see you.",
    "See you later my friend.",
    
    # More context
    "How are you doing these days?",
    "What are you working on now?",
    "Where are you going today?",
    "Why did you choose that?",
    "Who is coming to the party?",
] * 30  # Repeat 30 times to get ~2400 sentences

print(f"Training on {len(training_sentences)} sentences...")
predictor.train_from_sentences(training_sentences, save_cache=True)

print("\n" + "="*60)
print("Testing predictions:")
print("="*60)

test_phrases = [
    "hello my friend",
    "hello my",
    "I want to",
    "thank you",
    "how are",
    "see you",
    "my friend",
]

for phrase in test_phrases:
    predictions = predictor.predict(phrase, top_k=8)
    print(f"\n'{phrase}' → {predictions}")

print("\n" + "="*60)
print("✅ Rule-based model retrained successfully!")
print(f"Vocabulary size: {predictor.vocab_size}")
print("="*60)