#!/usr/bin/env python3
"""
Enhanced Rule-Based Predictive Keyboard
----------------------------------------
Features:
- N-gram models (unigram, bigram, trigram)
- Part-of-speech aware predictions
- Context-aware suggestions
- Smoothing for unseen n-grams
- Frequency-based ranking
"""

import re
import nltk
import math
import pickle
import os
from collections import defaultdict, Counter
from typing import List, Tuple, Dict

# Download required NLTK data
for package in ['punkt', 'averaged_perceptron_tagger', 'brown', 'stopwords']:
    try:
        nltk.data.find(f'tokenizers/{package}' if package == 'punkt' else f'taggers/{package}' if 'tagger' in package else f'corpora/{package}')
    except LookupError:
        print(f"Downloading NLTK package: {package}")
        nltk.download(package, quiet=True)

from nltk.corpus import stopwords
STOPWORDS = set(stopwords.words('english'))

def normalize_text(text: str) -> str:
    """Normalize text for processing"""
    # Fix the regex - remove double backslash
    text = text.lower().strip()
    # Keep alphanumeric, spaces, and apostrophes
    text = re.sub(r"[^a-z0-9\s']", ' ', text)
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

class EnhancedPredictiveKeyboard:
    """Enhanced rule-based predictive keyboard with n-gram models"""
    
    def __init__(self, cache_dir="cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
        # N-gram models
        self.unigram_counts = Counter()
        self.bigram_counts = defaultdict(Counter)
        self.trigram_counts = defaultdict(Counter)
        
        # POS patterns for common sequences
        self.pos_patterns = {
            'DT': ['NN', 'NNS', 'JJ'],  # Determiner -> Noun/Adjective
            'JJ': ['NN', 'NNS'],  # Adjective -> Noun
            'MD': ['VB', 'RB'],  # Modal -> Verb
            'TO': ['VB'],  # To -> Verb
            'PRP': ['VBP', 'VBZ', 'MD'],  # Pronoun -> Verb
            'VB': ['DT', 'PRP', 'RB', 'TO'],  # Verb -> various
            'VBZ': ['DT', 'RB', 'JJ'],  # Verb -> various
            'IN': ['DT', 'PRP', 'NN'],  # Preposition -> various
        }
        
        # Common phrase completions
        self.phrase_completions = {
            ('i', 'want', 'to'): ['go', 'eat', 'see', 'make', 'have', 'get', 'be'],
            ('i', 'am'): ['going', 'happy', 'sorry', 'sure', 'not', 'here', 'ready'],
            ('can', 'you'): ['help', 'please', 'tell', 'see', 'come', 'do'],
            ('how', 'are'): ['you', 'things', 'they', 'we'],
            ('what', 'is'): ['your', 'the', 'this', 'that', 'it'],
            ('thank', 'you'): ['for', 'very', 'so'],
            ('would', 'you'): ['like', 'please', 'mind', 'be'],
            ('do', 'you'): ['want', 'have', 'know', 'like', 'think'],
            ('let', 'me'): ['know', 'see', 'help', 'think'],
            ('see', 'you'): ['later', 'soon', 'tomorrow', 'there'],
        }
        
        # Context-aware word associations
        self.word_associations = {
            'hello': ['there', 'world', 'everyone', 'friend'],
            'good': ['morning', 'evening', 'night', 'luck', 'job', 'news'],
            'please': ['help', 'let', 'come', 'tell', 'wait'],
            'sorry': ['for', 'about', 'to', 'but'],
            'thank': ['you', 'god', 'goodness'],
            'love': ['you', 'it', 'this', 'that'],
            'need': ['to', 'help', 'you', 'more', 'some'],
            'want': ['to', 'you', 'me', 'it', 'some'],
            'time': ['to', 'for', 'is', 'will', 'has'],
        }
        
        self.vocab_size = 0
        self.trained = False
        
    def train_from_sentences(self, sentences: List[str], save_cache=True):
        """Train the model from a list of sentences"""
        print(f"Training on {len(sentences)} sentences...")
        
        all_tokens = []
        for sent in sentences:
            normalized = normalize_text(sent)
            if not normalized:
                continue
                
            tokens = nltk.word_tokenize(normalized)
            if len(tokens) < 2:
                continue
                
            all_tokens.extend(tokens)
            
            # Update unigram counts
            for token in tokens:
                self.unigram_counts[token] += 1
            
            # Update bigram counts
            for i in range(len(tokens) - 1):
                self.bigram_counts[tokens[i]][tokens[i + 1]] += 1
            
            # Update trigram counts
            for i in range(len(tokens) - 2):
                bigram_key = (tokens[i], tokens[i + 1])
                self.trigram_counts[bigram_key][tokens[i + 2]] += 1
        
        self.vocab_size = len(self.unigram_counts)
        self.trained = True
        
        print(f"Training complete. Vocabulary size: {self.vocab_size}")
        print(f"Bigrams: {len(self.bigram_counts)}, Trigrams: {len(self.trigram_counts)}")
        
        if save_cache:
            self.save_model()
    
    def save_model(self):
        """Save the trained model to cache"""
        cache_file = os.path.join(self.cache_dir, "rule_based_model.pkl")
        with open(cache_file, 'wb') as f:
            pickle.dump({
                'unigram': dict(self.unigram_counts),
                'bigram': {k: dict(v) for k, v in self.bigram_counts.items()},
                'trigram': {k: dict(v) for k, v in self.trigram_counts.items()},
                'vocab_size': self.vocab_size
            }, f)
        print(f"Model saved to {cache_file}")
    
    def load_model(self):
        """Load a cached model"""
        cache_file = os.path.join(self.cache_dir, "rule_based_model.pkl")
        if os.path.exists(cache_file):
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
                self.unigram_counts = Counter(data['unigram'])
                self.bigram_counts = defaultdict(Counter, 
                    {k: Counter(v) for k, v in data['bigram'].items()})
                self.trigram_counts = defaultdict(Counter,
                    {k: Counter(v) for k, v in data['trigram'].items()})
                self.vocab_size = data['vocab_size']
                self.trained = True
            print(f"Model loaded from {cache_file}")
            return True
        return False
    
    def predict(self, context: str, top_k: int = 5) -> List[str]:
        """Generate top-k predictions for the given context"""
        
        # Normalize and tokenize
        context = normalize_text(context)
        if not context:
            # Return most common words if no context
            return [word for word, _ in self.unigram_counts.most_common(top_k)]
        
        tokens = nltk.word_tokenize(context)
        if not tokens:
            return [word for word, _ in self.unigram_counts.most_common(top_k)]
        
        candidates = Counter()
        
        # 1. Check phrase completions (highest priority)
        for length in [3, 2]:
            if len(tokens) >= length:
                key = tuple(tokens[-length:])
                if key in self.phrase_completions:
                    for word in self.phrase_completions[key]:
                        candidates[word] += 100
                    break
        
        # 2. Trigram predictions
        if len(tokens) >= 2:
            bigram_key = (tokens[-2], tokens[-1])
            if bigram_key in self.trigram_counts:
                total = sum(self.trigram_counts[bigram_key].values())
                for word, count in self.trigram_counts[bigram_key].items():
                    # Use log probability with smoothing
                    score = math.log(count + 1) * 20
                    candidates[word] += score
        
        # 3. Bigram predictions
        last_word = tokens[-1]
        if last_word in self.bigram_counts:
            total = sum(self.bigram_counts[last_word].values())
            for word, count in self.bigram_counts[last_word].items():
                # Lower weight than trigrams
                score = math.log(count + 1) * 10
                candidates[word] += score
        
        # 4. Word associations
        if last_word in self.word_associations:
            for associated_word in self.word_associations[last_word]:
                candidates[associated_word] += 30
        
        # 5. POS-based predictions
        try:
            pos_tags = nltk.pos_tag(tokens)
            if pos_tags:
                last_pos = pos_tags[-1][1]
                if last_pos in self.pos_patterns:
                    expected_pos_list = self.pos_patterns[last_pos]
                    
                    # Find words matching expected POS
                    common_words = self.unigram_counts.most_common(500)
                    for word, freq in common_words:
                        word_pos = nltk.pos_tag([word])[0][1]
                        if word_pos in expected_pos_list:
                            candidates[word] += math.log(freq + 1) * 5
        except:
            pass  # Skip POS if it fails
        
        # 6. Add common words as fallback (with lower scores)
        if len(candidates) < top_k:
            for word, count in self.unigram_counts.most_common(50):
                if word not in STOPWORDS:
                    candidates[word] += math.log(count + 1)
        
        # Remove the last word from candidates (no self-loops)
        if last_word in candidates:
            del candidates[last_word]
        
        # Filter out very short words unless they're common
        filtered_candidates = Counter()
        for word, score in candidates.items():
            if len(word) > 1 or word in ['i', 'a']:
                filtered_candidates[word] = score
        
        # Get top-k predictions
        predictions = [word for word, _ in filtered_candidates.most_common(top_k)]
        
        # If we don't have enough predictions, add from unigrams
        while len(predictions) < top_k:
            for word, _ in self.unigram_counts.most_common(top_k * 3):
                if word not in predictions and word != last_word:
                    predictions.append(word)
                if len(predictions) >= top_k:
                    break
        
        return predictions[:top_k]

# Convenience functions for quick setup
def create_default_predictor(train_sentences=None):
    """Create and optionally train a predictor"""
    predictor = EnhancedPredictiveKeyboard()
    
    # Try to load cached model first
    if predictor.load_model():
        print("Loaded cached model")
        return predictor
    
    # If no cached model and no training sentences, use default
    if train_sentences is None:
        train_sentences = [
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
    
    predictor.train_from_sentences(train_sentences)
    return predictor

if __name__ == "__main__":
    # Demo usage
    predictor = create_default_predictor()
    
    test_phrases = [
        "I want to",
        "Can you",
        "Thank",
        "How are",
        "Please help",
        "Good",
    ]
    
    print("\n" + "="*50)
    print("Testing Enhanced Predictive Keyboard")
    print("="*50)
    
    for phrase in test_phrases:
        predictions = predictor.predict(phrase, top_k=5)
        print(f"\nInput: '{phrase}'")
        print(f"Predictions: {predictions}")
