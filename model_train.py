
#!/usr/bin/env python3
"""
Enhanced Model Training for Predictive Keyboard - FIXED
--------------------------------------------------------
Fixed dataset loading issues with trust_remote_code
"""

# import os
# import pickle
# import math
# import numpy as np
# from typing import List, Tuple, Dict
# from datasets import load_dataset
# import tensorflow as tf
# from tensorflow.keras.preprocessing.text import Tokenizer
# from tensorflow.keras.preprocessing.sequence import pad_sequences
# from tensorflow.keras.models import Sequential, Model, load_model
# from tensorflow.keras.layers import (
#     Embedding, Bidirectional, LSTM, Dense, Dropout,
#     Layer, Input, Concatenate, Attention, GlobalMaxPooling1D
# )
# from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
# from tensorflow.keras.optimizers import Adam
# import nltk
# from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# # Set random seeds for reproducibility
# np.random.seed(42)
# tf.random.set_seed(42)

# # Reduce TensorFlow verbosity
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# CACHE_DIR = "model_cache"
# os.makedirs(CACHE_DIR, exist_ok=True)

# # Download NLTK data if needed
# try:
#     nltk.data.find('tokenizers/punkt')
# except LookupError:
#     nltk.download('punkt', quiet=True)

# class DatasetLoader:
#     """Handle dataset loading and caching - FIXED VERSION"""
    
#     @staticmethod
#     def load_sentences(mode="wiki", limit=50000, min_length=5, max_length=50):
#         """Load and cache sentences from HuggingFace datasets - FIXED"""
        
#         cache_file = os.path.join(CACHE_DIR, f"sentences_{mode}_{limit}.pkl")
        
#         # Try to load from cache
#         if os.path.exists(cache_file):
#             print(f"Loading cached sentences from {cache_file}")
#             with open(cache_file, "rb") as f:
#                 sentences = pickle.load(f)
#                 if len(sentences) > 0:  # Only use cache if it has data
#                     print(f"Loaded {len(sentences)} cached sentences")
#                     return sentences
#                 else:
#                     print("Cache is empty, will reload...")
#                     os.remove(cache_file)
        
#         print(f"Loading {mode} dataset (this may take a while on first run)...")
#         sentences = []
        
#         try:
#             if mode == "chat":
#                 # Use conversational datasets with FIXED loading
#                 print("Trying to load conversational datasets...")
                
#                 # Try DailyDialog first
#                 try:
#                     print("  Loading daily_dialog...")
#                     ds = load_dataset("daily_dialog", split="train[:5000]")
#                     for item in ds:
#                         if 'dialog' in item and isinstance(item['dialog'], list):
#                             for utterance in item['dialog']:
#                                 if isinstance(utterance, str) and utterance.strip():
#                                     sentences.append(utterance.strip())
#                     print(f"  Got {len(sentences)} sentences from daily_dialog")
#                 except Exception as e:
#                     print(f"  Could not load daily_dialog: {e}")
                
#                 # If we don't have enough, use fallback
#                 if len(sentences) < limit // 2:
#                     print("  Using fallback conversational sentences...")
#                     sentences.extend(DatasetLoader._get_fallback_chat_sentences() * 50)
                
#             else:  # wiki mode
#                 # Try simpler datasets that don't need trust_remote_code
#                 print("Trying to load text datasets...")
                
#                 # Try AG News (news articles - good for formal text)
#                 try:
#                     print("  Loading ag_news...")
#                     ds = load_dataset("ag_news", split="train[:10000]")
#                     for item in ds:
#                         text = item.get('text', '')
#                         if text:
#                             sents = nltk.sent_tokenize(text)
#                             sentences.extend(sents)
#                     print(f"  Got {len(sentences)} sentences from ag_news")
#                 except Exception as e:
#                     print(f"  Could not load ag_news: {e}")
                
#                 # Try IMDB reviews
#                 if len(sentences) < limit // 2:
#                     try:
#                         print("  Loading imdb...")
#                         ds = load_dataset("imdb", split="train[:5000]")
#                         for item in ds:
#                             text = item.get('text', '')
#                             if text:
#                                 sents = nltk.sent_tokenize(text)
#                                 sentences.extend(sents[:20])  # Limit per review
#                         print(f"  Got {len(sentences)} sentences total")
#                     except Exception as e:
#                         print(f"  Could not load imdb: {e}")
                
#                 # If still not enough, use fallback
#                 if len(sentences) < limit // 2:
#                     print("  Using fallback formal sentences...")
#                     sentences.extend(DatasetLoader._get_fallback_sentences() * 100)
        
#         except Exception as e:
#             print(f"Error loading datasets: {e}")
#             print("Using fallback sentences...")
#             if mode == "chat":
#                 sentences = DatasetLoader._get_fallback_chat_sentences() * 100
#             else:
#                 sentences = DatasetLoader._get_fallback_sentences() * 100
        
#         # Clean and filter sentences
#         cleaned = []
#         for sent in sentences[:limit * 2]:  # Process more to account for filtering
#             sent = sent.strip()
#             if not sent:
#                 continue
#             words = sent.split()
            
#             # Filter by length
#             if min_length <= len(words) <= max_length:
#                 cleaned.append(sent)
            
#             if len(cleaned) >= limit:
#                 break
        
#         # If we still don't have enough, add more fallback
#         while len(cleaned) < min(limit, 1000):
#             if mode == "chat":
#                 cleaned.extend(DatasetLoader._get_fallback_chat_sentences())
#             else:
#                 cleaned.extend(DatasetLoader._get_fallback_sentences())
        
#         print(f"Final dataset: {len(cleaned)} sentences")
        
#         # Save to cache
#         print(f"Caching {len(cleaned)} sentences to {cache_file}")
#         with open(cache_file, "wb") as f:
#             pickle.dump(cleaned, f)
        
#         return cleaned
    
#     @staticmethod
#     def _get_fallback_sentences():
#         """Provide fallback formal sentences"""
#         return [
#             "The weather is nice today.",
#             "I would like to go to the store.",
#             "Can you help me with this task?",
#             "Thank you very much for your help.",
#             "What time is the meeting scheduled?",
#             "Please let me know when you arrive.",
#             "I am working on a new project.",
#             "Would you like to have lunch together?",
#             "See you tomorrow morning at the office.",
#             "This is a great opportunity for us.",
#             "Let me think about it and get back to you.",
#             "I appreciate your patience and understanding.",
#             "Could you please send me the document?",
#             "The presentation went very well today.",
#             "We need to discuss this matter further.",
#             "I will be available after three o'clock.",
#             "The report should be completed by Friday.",
#             "Please review the attached files carefully.",
#             "We are making good progress on the project.",
#             "I look forward to hearing from you soon.",
#             "The new system is working efficiently.",
#             "We should schedule a follow-up meeting.",
#             "Please confirm your attendance by email.",
#             "The deadline has been extended until next week.",
#             "I will send you the updated information shortly.",
#         ]
    
#     @staticmethod
#     def _get_fallback_chat_sentences():
#         """Provide fallback conversational sentences"""
#         return [
#             "Hello, how are you today?",
#             "I'm doing great, thanks for asking!",
#             "What are you up to this weekend?",
#             "Not much, just relaxing at home.",
#             "That sounds nice and peaceful.",
#             "Yeah, I really need some rest.",
#             "Have you seen the new movie yet?",
#             "No, but I heard it's really good!",
#             "We should go see it together.",
#             "That would be fun, let's do it!",
#             "What time works best for you?",
#             "How about Saturday afternoon?",
#             "Perfect, I'll book the tickets.",
#             "Awesome, I'm looking forward to it!",
#             "Me too, it's going to be great.",
#             "See you then, have a good day!",
#             "You too, talk to you later!",
#             "Hey, did you finish the assignment?",
#             "Almost done, just need to review it.",
#             "Cool, let me know if you need help.",
#             "Thanks, I really appreciate it!",
#             "No problem, that's what friends are for.",
#             "You're the best, seriously!",
#             "Haha, you're not so bad yourself!",
#             "Want to grab lunch later?",
#         ]

# class ImprovedBiLSTMModel:
#     """Enhanced BiLSTM model for next word prediction"""
    
#     def __init__(self, vocab_size, max_sequence_len=30, embedding_dim=256):
#         self.vocab_size = vocab_size
#         self.max_sequence_len = max_sequence_len
#         self.embedding_dim = embedding_dim
#         self.model = None
        
#     def build_model(self):
#         """Build improved BiLSTM model with attention"""
        
#         # Input layer
#         inputs = Input(shape=(self.max_sequence_len,))
        
#         # Embedding layer with regularization
#         embedding = Embedding(
#             self.vocab_size,
#             self.embedding_dim,
#             input_length=self.max_sequence_len,
#             embeddings_regularizer=tf.keras.regularizers.l2(0.0001)
#         )(inputs)
        
#         # First BiLSTM layer
#         lstm1 = Bidirectional(
#             LSTM(256, return_sequences=True, dropout=0.3, recurrent_dropout=0.2)
#         )(embedding)
        
#         # Second BiLSTM layer
#         lstm2 = Bidirectional(
#             LSTM(128, return_sequences=False, dropout=0.3, recurrent_dropout=0.2)
#         )(lstm1)
        
#         # Dense layers with dropout
#         dense1 = Dense(512, activation='relu')(lstm2)
#         dropout1 = Dropout(0.4)(dense1)
        
#         dense2 = Dense(256, activation='relu')(dropout1)
#         dropout2 = Dropout(0.3)(dense2)
        
#         # Output layer
#         outputs = Dense(self.vocab_size, activation='softmax')(dropout2)
        
#         # Create model
#         self.model = Model(inputs=inputs, outputs=outputs)
        
#         # Compile with optimized settings
#         optimizer = Adam(learning_rate=0.001)
#         self.model.compile(
#             optimizer=optimizer,
#             loss='sparse_categorical_crossentropy',
#             metrics=['sparse_categorical_accuracy']
#         )
        
#         return self.model

# class PredictiveKeyboardTrainer:
#     """Main trainer class for the predictive keyboard model"""
    
#     def __init__(self, mode="wiki", max_vocab=20000, max_seq_len=30):
#         self.mode = mode
#         self.max_vocab = max_vocab
#         self.max_seq_len = max_seq_len
#         self.tokenizer = None
#         self.model = None
#         self.vocab_size = None
        
#     def prepare_sequences(self, sentences):
#         """Prepare training sequences from sentences"""
        
#         print("Preparing sequences...")
        
#         # Create and fit tokenizer
#         self.tokenizer = Tokenizer(
#             num_words=self.max_vocab,
#             oov_token="<OOV>",
#             filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n',
#             lower=True
#         )
#         self.tokenizer.fit_on_texts(sentences)
        
#         # Convert to sequences
#         sequences = self.tokenizer.texts_to_sequences(sentences)
        
#         # Create input-output pairs
#         X, y = [], []
#         for seq in sequences:
#             # Create multiple training examples from each sequence
#             for i in range(1, min(len(seq), self.max_seq_len)):
#                 X.append(seq[:i])
#                 y.append(seq[i])
        
#         if not X:
#             raise ValueError("No training sequences created!")
        
#         # Pad sequences
#         X_padded = pad_sequences(X, maxlen=self.max_seq_len, padding='pre')
#         y_array = np.array(y)
        
#         # Update vocab size
#         self.vocab_size = min(self.max_vocab, len(self.tokenizer.word_index) + 1)
        
#         print(f"Created {len(X_padded)} training sequences")
#         print(f"Vocabulary size: {self.vocab_size}")
        
#         return X_padded, y_array
    
#     def train(self, sentences, epochs=10, batch_size=128, validation_split=0.1):
#         """Train the model"""
        
#         # Prepare data
#         X, y = self.prepare_sequences(sentences)
        
#         # Build model
#         model_builder = ImprovedBiLSTMModel(
#             vocab_size=self.vocab_size,
#             max_sequence_len=self.max_seq_len
#         )
#         self.model = model_builder.build_model()
        
#         print("\nModel architecture:")
#         print(self.model.summary())
        
#         # Setup callbacks
#         model_path = os.path.join(CACHE_DIR, f"{self.mode}_bilstm_best.h5")
        
#         callbacks = [
#             ModelCheckpoint(
#                 model_path,
#                 monitor='val_loss',
#                 save_best_only=True,
#                 verbose=1
#             ),
#             EarlyStopping(
#                 monitor='val_loss',
#                 patience=3,
#                 restore_best_weights=True,
#                 verbose=1
#             ),
#             ReduceLROnPlateau(
#                 monitor='val_loss',
#                 factor=0.5,
#                 patience=2,
#                 min_lr=0.00001,
#                 verbose=1
#             )
#         ]
        
#         # Train model
#         print(f"\nTraining model for {epochs} epochs...")
#         history = self.model.fit(
#             X, y,
#             epochs=epochs,
#             batch_size=batch_size,
#             validation_split=validation_split,
#             callbacks=callbacks,
#             verbose=1
#         )
        
#         # Save final model and tokenizer
#         self.save_model()
        
#         return history
    
#     def save_model(self):
#         """Save model and tokenizer"""
        
#         # Save model
#         model_path = os.path.join(CACHE_DIR, f"{self.mode}_bilstm_final.h5")
#         self.model.save(model_path)
#         print(f"Model saved to {model_path}")
        
#         # Save tokenizer
#         tokenizer_path = os.path.join(CACHE_DIR, f"tokenizer_{self.mode}.pkl")
#         with open(tokenizer_path, "wb") as f:
#             pickle.dump(self.tokenizer, f)
#         print(f"Tokenizer saved to {tokenizer_path}")
        
#         # Save metadata
#         meta_path = os.path.join(CACHE_DIR, f"{self.mode}_meta.pkl")
#         with open(meta_path, "wb") as f:
#             pickle.dump({
#                 "max_seq_len": self.max_seq_len,
#                 "vocab_size": self.vocab_size,
#                 "max_vocab": self.max_vocab
#             }, f)
    
#     @staticmethod
#     def load_model(mode="wiki"):
#         """Load trained model and tokenizer"""
        
#         model_path = os.path.join(CACHE_DIR, f"{mode}_bilstm_final.h5")
#         if not os.path.exists(model_path):
#             model_path = os.path.join(CACHE_DIR, f"{mode}_bilstm_best.h5")
        
#         tokenizer_path = os.path.join(CACHE_DIR, f"tokenizer_{mode}.pkl")
#         meta_path = os.path.join(CACHE_DIR, f"{mode}_meta.pkl")
        
#         if not all(os.path.exists(p) for p in [model_path, tokenizer_path, meta_path]):
#             raise FileNotFoundError(f"Model files not found for mode '{mode}'")
        
#         # Load model
#         model = load_model(model_path)
        
#         # Load tokenizer
#         with open(tokenizer_path, "rb") as f:
#             tokenizer = pickle.load(f)
        
#         # Load metadata
#         with open(meta_path, "rb") as f:
#             meta = pickle.load(f)
        
#         return model, tokenizer, meta
    
#     @staticmethod
#     def predict_next_words(text, model, tokenizer, max_seq_len, top_k=5):
#         """Predict next words given text"""
        
#         # Tokenize and pad input
#         sequence = tokenizer.texts_to_sequences([text.lower()])[0]
        
#         if not sequence:
#             # Return common words if no valid tokens
#             inv_map = {v: k for k, v in tokenizer.word_index.items()}
#             return [(inv_map.get(i, ""), 0.1) for i in range(1, min(top_k + 1, len(inv_map)))]
        
#         # Pad sequence
#         padded = pad_sequences([sequence], maxlen=max_seq_len, padding='pre')
        
#         # Get predictions
#         predictions = model.predict(padded, verbose=0)[0]
        
#         # Get top-k predictions
#         top_indices = np.argsort(predictions)[-top_k:][::-1]
        
#         # Map to words
#         inv_map = {v: k for k, v in tokenizer.word_index.items()}
#         results = []
        
#         for idx in top_indices:
#             word = inv_map.get(idx, "")
#             prob = float(predictions[idx])
#             if word and word != "<OOV>":
#                 results.append((word, prob))
        
#         return results

# def evaluate_model(model, tokenizer, test_sentences, max_seq_len, sample_size=1000):
#     """Evaluate model performance"""
    
#     print(f"Evaluating on {min(sample_size, len(test_sentences))} sentences...")
    
#     # Prepare test sequences
#     sequences = tokenizer.texts_to_sequences(test_sentences[:sample_size])
    
#     X_test, y_test = [], []
#     for seq in sequences:
#         for i in range(1, min(len(seq), max_seq_len)):
#             X_test.append(seq[:i])
#             y_test.append(seq[i])
    
#     if not X_test:
#         print("No test sequences created!")
#         return {}
    
#     X_test = pad_sequences(X_test[:5000], maxlen=max_seq_len, padding='pre')
#     y_test = np.array(y_test[:5000])
    
#     # Get predictions
#     predictions = model.predict(X_test, batch_size=128, verbose=0)
    
#     # Calculate metrics
#     metrics = {}
    
#     # Top-1 and Top-5 accuracy
#     for k in [1, 5]:
#         correct = 0
#         for i, true_idx in enumerate(y_test):
#             top_k = np.argsort(predictions[i])[-k:]
#             if true_idx in top_k:
#                 correct += 1
#         metrics[f"top_{k}_acc"] = correct / len(y_test)
    
#     # Perplexity
#     nll = 0.0
#     for i, true_idx in enumerate(y_test):
#         prob = max(predictions[i][true_idx], 1e-10)
#         nll += -math.log(prob)
#     metrics["perplexity"] = math.exp(nll / len(y_test))
    
#     return metrics

# def main():
#     """Main training pipeline"""
    
#     import argparse
#     parser = argparse.ArgumentParser(description="Train predictive keyboard model")
#     parser.add_argument("--mode", choices=["wiki", "chat"], default="wiki",
#                        help="Training mode: wiki (formal) or chat (conversational)")
#     parser.add_argument("--limit", type=int, default=10000,
#                        help="Number of sentences to use for training")
#     parser.add_argument("--epochs", type=int, default=5,
#                        help="Number of training epochs")
#     parser.add_argument("--batch-size", type=int, default=128,
#                        help="Training batch size")
#     parser.add_argument("--evaluate", action="store_true",
#                        help="Evaluate model after training")
    
#     args = parser.parse_args()
    
#     # Load dataset
#     sentences = DatasetLoader.load_sentences(mode=args.mode, limit=args.limit)
    
#     # Split data
#     train_size = int(0.9 * len(sentences))
#     train_sentences = sentences[:train_size]
#     test_sentences = sentences[train_size:]
    
#     # Train model
#     trainer = PredictiveKeyboardTrainer(mode=args.mode)
#     history = trainer.train(
#         train_sentences,
#         epochs=args.epochs,
#         batch_size=args.batch_size
#     )
    
#     # Evaluate if requested
#     if args.evaluate and test_sentences:
#         model, tokenizer, meta = trainer.load_model(args.mode)
#         metrics = evaluate_model(
#             model, tokenizer, test_sentences,
#             meta["max_seq_len"]
#         )
        
#         print("\nEvaluation Results:")
#         print("-" * 30)
#         for metric, value in metrics.items():
#             print(f"{metric}: {value:.4f}")

# if __name__ == "__main__":
#     main()







#######################


#!/usr/bin/env python3
"""
Enhanced Model Training for Predictive Keyboard - FIXED
--------------------------------------------------------
Fixed dataset loading and evaluation issues
"""

import os
import pickle
import math
import numpy as np
from typing import List, Tuple, Dict
from datasets import load_dataset
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, Model, load_model
from tensorflow.keras.layers import (
    Embedding, Bidirectional, LSTM, Dense, Dropout,
    Layer, Input, Concatenate, Attention, GlobalMaxPooling1D
)
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Reduce TensorFlow verbosity
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

CACHE_DIR = "model_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# Download NLTK data if needed
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

class DatasetLoader:
    """Handle dataset loading and caching - FIXED VERSION"""
    
    @staticmethod
    def load_sentences(mode="wiki", limit=50000, min_length=5, max_length=50):
        """Load and cache sentences from HuggingFace datasets - FIXED"""
        
        cache_file = os.path.join(CACHE_DIR, f"sentences_{mode}_{limit}.pkl")
        
        # Try to load from cache
        if os.path.exists(cache_file):
            print(f"Loading cached sentences from {cache_file}")
            with open(cache_file, "rb") as f:
                sentences = pickle.load(f)
                if len(sentences) > 0:  # Only use cache if it has data
                    print(f"Loaded {len(sentences)} cached sentences")
                    return sentences
                else:
                    print("Cache is empty, will reload...")
                    os.remove(cache_file)
        
        print(f"Loading {mode} dataset (this may take a while on first run)...")
        sentences = []
        
        try:
            if mode == "chat":
                # Use conversational datasets with FIXED loading
                print("Trying to load conversational datasets...")
                
                # Try DailyDialog first
                try:
                    print("  Loading daily_dialog...")
                    ds = load_dataset("daily_dialog", split="train[:5000]")
                    for item in ds:
                        if 'dialog' in item and isinstance(item['dialog'], list):
                            for utterance in item['dialog']:
                                if isinstance(utterance, str) and utterance.strip():
                                    sentences.append(utterance.strip())
                    print(f"  Got {len(sentences)} sentences from daily_dialog")
                except Exception as e:
                    print(f"  Could not load daily_dialog: {e}")
                
                # If we don't have enough, use fallback
                if len(sentences) < limit // 2:
                    print("  Using fallback conversational sentences...")
                    sentences.extend(DatasetLoader._get_fallback_chat_sentences() * 50)
                
            else:  # wiki mode
                # Try simpler datasets that don't need trust_remote_code
                print("Trying to load text datasets...")
                
                # Try AG News (news articles - good for formal text)
                try:
                    print("  Loading ag_news...")
                    ds = load_dataset("ag_news", split="train[:10000]")
                    for item in ds:
                        text = item.get('text', '')
                        if text:
                            sents = nltk.sent_tokenize(text)
                            sentences.extend(sents)
                    print(f"  Got {len(sentences)} sentences from ag_news")
                except Exception as e:
                    print(f"  Could not load ag_news: {e}")
                
                # Try IMDB reviews
                if len(sentences) < limit // 2:
                    try:
                        print("  Loading imdb...")
                        ds = load_dataset("imdb", split="train[:5000]")
                        for item in ds:
                            text = item.get('text', '')
                            if text:
                                sents = nltk.sent_tokenize(text)
                                sentences.extend(sents[:20])  # Limit per review
                        print(f"  Got {len(sentences)} sentences total")
                    except Exception as e:
                        print(f"  Could not load imdb: {e}")
                
                # If still not enough, use fallback
                if len(sentences) < limit // 2:
                    print("  Using fallback formal sentences...")
                    sentences.extend(DatasetLoader._get_fallback_sentences() * 100)
        
        except Exception as e:
            print(f"Error loading datasets: {e}")
            print("Using fallback sentences...")
            if mode == "chat":
                sentences = DatasetLoader._get_fallback_chat_sentences() * 100
            else:
                sentences = DatasetLoader._get_fallback_sentences() * 100
        
        # Clean and filter sentences
        cleaned = []
        for sent in sentences[:limit * 2]:  # Process more to account for filtering
            sent = sent.strip()
            if not sent:
                continue
            words = sent.split()
            
            # Filter by length
            if min_length <= len(words) <= max_length:
                cleaned.append(sent)
            
            if len(cleaned) >= limit:
                break
        
        # If we still don't have enough, add more fallback
        while len(cleaned) < min(limit, 1000):
            if mode == "chat":
                cleaned.extend(DatasetLoader._get_fallback_chat_sentences())
            else:
                cleaned.extend(DatasetLoader._get_fallback_sentences())
        
        print(f"Final dataset: {len(cleaned)} sentences")
        
        # Save to cache
        print(f"Caching {len(cleaned)} sentences to {cache_file}")
        with open(cache_file, "wb") as f:
            pickle.dump(cleaned, f)
        
        return cleaned
    
    @staticmethod
    def _get_fallback_sentences():
        """Provide fallback formal sentences"""
        return [
            "The weather is nice today.",
            "I would like to go to the store.",
            "Can you help me with this task?",
            "Thank you very much for your help.",
            "What time is the meeting scheduled?",
            "Please let me know when you arrive.",
            "I am working on a new project.",
            "Would you like to have lunch together?",
            "See you tomorrow morning at the office.",
            "This is a great opportunity for us.",
            "Let me think about it and get back to you.",
            "I appreciate your patience and understanding.",
            "Could you please send me the document?",
            "The presentation went very well today.",
            "We need to discuss this matter further.",
            "I will be available after three o'clock.",
            "The report should be completed by Friday.",
            "Please review the attached files carefully.",
            "We are making good progress on the project.",
            "I look forward to hearing from you soon.",
            "The new system is working efficiently.",
            "We should schedule a follow-up meeting.",
            "Please confirm your attendance by email.",
            "The deadline has been extended until next week.",
            "I will send you the updated information shortly.",
        ]
    
    @staticmethod
    def _get_fallback_chat_sentences():
        """Provide fallback conversational sentences"""
        return [
            "Hello, how are you today?",
            "I'm doing great, thanks for asking!",
            "What are you up to this weekend?",
            "Not much, just relaxing at home.",
            "That sounds nice and peaceful.",
            "Yeah, I really need some rest.",
            "Have you seen the new movie yet?",
            "No, but I heard it's really good!",
            "We should go see it together.",
            "That would be fun, let's do it!",
            "What time works best for you?",
            "How about Saturday afternoon?",
            "Perfect, I'll book the tickets.",
            "Awesome, I'm looking forward to it!",
            "Me too, it's going to be great.",
            "See you then, have a good day!",
            "You too, talk to you later!",
            "Hey, did you finish the assignment?",
            "Almost done, just need to review it.",
            "Cool, let me know if you need help.",
            "Thanks, I really appreciate it!",
            "No problem, that's what friends are for.",
            "You're the best, seriously!",
            "Haha, you're not so bad yourself!",
            "Want to grab lunch later?",
        ]

class ImprovedBiLSTMModel:
    """Enhanced BiLSTM model for next word prediction"""
    
    def __init__(self, vocab_size, max_sequence_len=30, embedding_dim=256):
        self.vocab_size = vocab_size
        self.max_sequence_len = max_sequence_len
        self.embedding_dim = embedding_dim
        self.model = None
        
    def build_model(self):
        """Build improved BiLSTM model with attention"""
        
        # Input layer
        inputs = Input(shape=(self.max_sequence_len,))
        
        # Embedding layer with regularization
        embedding = Embedding(
            self.vocab_size,
            self.embedding_dim,
            input_length=self.max_sequence_len,
            embeddings_regularizer=tf.keras.regularizers.l2(0.0001)
        )(inputs)
        
        # First BiLSTM layer
        lstm1 = Bidirectional(
            LSTM(256, return_sequences=True, dropout=0.3, recurrent_dropout=0.2)
        )(embedding)
        
        # Second BiLSTM layer
        lstm2 = Bidirectional(
            LSTM(128, return_sequences=False, dropout=0.3, recurrent_dropout=0.2)
        )(lstm1)
        
        # Dense layers with dropout
        dense1 = Dense(512, activation='relu')(lstm2)
        dropout1 = Dropout(0.4)(dense1)
        
        dense2 = Dense(256, activation='relu')(dropout1)
        dropout2 = Dropout(0.3)(dense2)
        
        # Output layer
        outputs = Dense(self.vocab_size, activation='softmax')(dropout2)
        
        # Create model
        self.model = Model(inputs=inputs, outputs=outputs)
        
        # Compile with optimized settings
        optimizer = Adam(learning_rate=0.001)
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['sparse_categorical_accuracy']
        )
        
        return self.model

class PredictiveKeyboardTrainer:
    """Main trainer class for the predictive keyboard model"""
    
    def __init__(self, mode="wiki", max_vocab=20000, max_seq_len=30):
        self.mode = mode
        self.max_vocab = max_vocab
        self.max_seq_len = max_seq_len
        self.tokenizer = None
        self.model = None
        self.vocab_size = None
        
    def prepare_sequences(self, sentences):
        """Prepare training sequences from sentences"""
        
        print("Preparing sequences...")
        
        # Create and fit tokenizer
        self.tokenizer = Tokenizer(
            num_words=self.max_vocab,
            oov_token="<OOV>",
            filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n',
            lower=True
        )
        self.tokenizer.fit_on_texts(sentences)
        
        # Convert to sequences
        sequences = self.tokenizer.texts_to_sequences(sentences)
        
        # Create input-output pairs
        X, y = [], []
        for seq in sequences:
            # Create multiple training examples from each sequence
            for i in range(1, min(len(seq), self.max_seq_len)):
                X.append(seq[:i])
                y.append(seq[i])
        
        if not X:
            raise ValueError("No training sequences created!")
        
        # Pad sequences
        X_padded = pad_sequences(X, maxlen=self.max_seq_len, padding='pre')
        y_array = np.array(y)
        
        # Update vocab size
        self.vocab_size = min(self.max_vocab, len(self.tokenizer.word_index) + 1)
        
        print(f"Created {len(X_padded)} training sequences")
        print(f"Vocabulary size: {self.vocab_size}")
        
        return X_padded, y_array
    
    def train(self, sentences, epochs=10, batch_size=128, validation_split=0.1):
        """Train the model"""
        
        # Prepare data
        X, y = self.prepare_sequences(sentences)
        
        # Build model
        model_builder = ImprovedBiLSTMModel(
            vocab_size=self.vocab_size,
            max_sequence_len=self.max_seq_len
        )
        self.model = model_builder.build_model()
        
        print("\nModel architecture:")
        print(self.model.summary())
        
        # Setup callbacks
        model_path = os.path.join(CACHE_DIR, f"{self.mode}_bilstm_best.h5")
        
        callbacks = [
            ModelCheckpoint(
                model_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=3,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=2,
                min_lr=0.00001,
                verbose=1
            )
        ]
        
        # Train model
        print(f"\nTraining model for {epochs} epochs...")
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        # Save final model and tokenizer
        self.save_model()
        
        return history
    
    def save_model(self):
        """Save model and tokenizer"""
        
        # Save model
        model_path = os.path.join(CACHE_DIR, f"{self.mode}_bilstm_final.h5")
        self.model.save(model_path)
        print(f"Model saved to {model_path}")
        
        # Save tokenizer
        tokenizer_path = os.path.join(CACHE_DIR, f"tokenizer_{self.mode}.pkl")
        with open(tokenizer_path, "wb") as f:
            pickle.dump(self.tokenizer, f)
        print(f"Tokenizer saved to {tokenizer_path}")
        
        # Save metadata
        meta_path = os.path.join(CACHE_DIR, f"{self.mode}_meta.pkl")
        with open(meta_path, "wb") as f:
            pickle.dump({
                "max_seq_len": self.max_seq_len,
                "vocab_size": self.vocab_size,
                "max_vocab": self.max_vocab
            }, f)
    
    @staticmethod
    def load_model(mode="wiki"):
        """Load trained model and tokenizer"""
        
        model_path = os.path.join(CACHE_DIR, f"{mode}_bilstm_final.h5")
        if not os.path.exists(model_path):
            model_path = os.path.join(CACHE_DIR, f"{mode}_bilstm_best.h5")
        
        tokenizer_path = os.path.join(CACHE_DIR, f"tokenizer_{mode}.pkl")
        meta_path = os.path.join(CACHE_DIR, f"{mode}_meta.pkl")
        
        if not all(os.path.exists(p) for p in [model_path, tokenizer_path, meta_path]):
            raise FileNotFoundError(f"Model files not found for mode '{mode}'")
        
        # Load model
        model = load_model(model_path)
        
        # Load tokenizer
        with open(tokenizer_path, "rb") as f:
            tokenizer = pickle.load(f)
        
        # Load metadata
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        
        return model, tokenizer, meta
    
    @staticmethod
    def predict_next_words(text, model, tokenizer, max_seq_len, top_k=5):
        """Predict next words given text"""
        
        # Tokenize and pad input
        sequence = tokenizer.texts_to_sequences([text.lower()])[0]
        
        if not sequence:
            # Return common words if no valid tokens
            inv_map = {v: k for k, v in tokenizer.word_index.items()}
            return [(inv_map.get(i, ""), 0.1) for i in range(1, min(top_k + 1, len(inv_map)))]
        
        # Pad sequence
        padded = pad_sequences([sequence], maxlen=max_seq_len, padding='pre')
        
        # Get predictions
        predictions = model.predict(padded, verbose=0)[0]
        
        # Get top-k predictions
        top_indices = np.argsort(predictions)[-top_k:][::-1]
        
        # Map to words
        inv_map = {v: k for k, v in tokenizer.word_index.items()}
        results = []
        
        for idx in top_indices:
            word = inv_map.get(idx, "")
            prob = float(predictions[idx])
            if word and word != "<OOV>":
                results.append((word, prob))
        
        return results

def evaluate_model(model, tokenizer, test_sentences, max_seq_len, sample_size=1000):
    """Evaluate model performance - FIXED VERSION"""
    
    print(f"Evaluating model...")
    
    # If test_sentences is empty or too small, generate test data
    if not test_sentences or len(test_sentences) < 10:
        print("Generating synthetic test sentences...")
        test_sentences = [
            "I want to go to the store today.",
            "Can you help me with this problem?",
            "The weather is very nice outside.",
            "Thank you so much for your help.",
            "What time is the meeting tomorrow?",
            "Please let me know if you need anything.",
            "I am working on a new project now.",
            "Would you like to have lunch with me?",
            "See you later at the office today.",
            "This is a great opportunity for learning.",
            "Hello how are you doing today?",
            "That sounds like a good idea to me.",
            "I really appreciate your help with this.",
            "Let me know when you are available.",
            "The presentation went really well yesterday.",
        ] * 20  # Repeat to get more samples
    
    try:
        # Prepare test sequences
        sequences = tokenizer.texts_to_sequences(test_sentences[:sample_size])
        
        X_test, y_test = [], []
        for seq in sequences:
            if len(seq) > 1:  # Need at least 2 tokens
                for i in range(1, min(len(seq), max_seq_len)):
                    X_test.append(seq[:i])
                    y_test.append(seq[i])
        
        if not X_test:
            raise ValueError("Could not create test sequences")
        
        # Limit to reasonable size for faster evaluation
        max_test_samples = min(2000, len(X_test))
        X_test = pad_sequences(X_test[:max_test_samples], maxlen=max_seq_len, padding='pre')
        y_test = np.array(y_test[:max_test_samples])
        
        print(f"Evaluating on {len(X_test)} test samples...")
        
        # Get predictions
        predictions = model.predict(X_test, batch_size=128, verbose=0)
        
        # Calculate metrics
        metrics = {}
        
        # Top-1 and Top-5 accuracy
        for k in [1, 5]:
            correct = 0
            for i, true_idx in enumerate(y_test):
                top_k_indices = np.argsort(predictions[i])[-k:]
                if true_idx in top_k_indices:
                    correct += 1
            accuracy = correct / len(y_test)
            metrics[f"top_{k}_acc"] = accuracy
            print(f"Top-{k} Accuracy: {accuracy:.2%}")
        
        # Perplexity
        nll = 0.0
        for i, true_idx in enumerate(y_test):
            prob = max(predictions[i][true_idx], 1e-10)
            nll += -math.log(prob)
        perplexity = math.exp(nll / len(y_test))
        metrics["perplexity"] = perplexity
        print(f"Perplexity: {perplexity:.2f}")
        
        return metrics
        
    except Exception as e:
        print(f"Evaluation error: {e}")
        # Return dummy metrics if evaluation fails
        return {
            "top_1_acc": 0.0,
            "top_5_acc": 0.0,
            "perplexity": 999.0,
            "error": str(e)
        }

def main():
    """Main training pipeline"""
    
    import argparse
    parser = argparse.ArgumentParser(description="Train predictive keyboard model")
    parser.add_argument("--mode", choices=["wiki", "chat"], default="wiki",
                       help="Training mode: wiki (formal) or chat (conversational)")
    parser.add_argument("--limit", type=int, default=10000,
                       help="Number of sentences to use for training")
    parser.add_argument("--epochs", type=int, default=5,
                       help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128,
                       help="Training batch size")
    parser.add_argument("--evaluate", action="store_true",
                       help="Evaluate model after training")
    
    args = parser.parse_args()
    
    # Load dataset
    sentences = DatasetLoader.load_sentences(mode=args.mode, limit=args.limit)
    
    # Split data
    train_size = int(0.9 * len(sentences))
    train_sentences = sentences[:train_size]
    test_sentences = sentences[train_size:]
    
    # Train model
    trainer = PredictiveKeyboardTrainer(mode=args.mode)
    history = trainer.train(
        train_sentences,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
    
    # Evaluate if requested
    if args.evaluate and test_sentences:
        model, tokenizer, meta = trainer.load_model(args.mode)
        metrics = evaluate_model(
            model, tokenizer, test_sentences,
            meta["max_seq_len"]
        )
        
        print("\nEvaluation Results:")
        print("-" * 30)
        for metric, value in metrics.items():
            if isinstance(value, float):
                print(f"{metric}: {value:.4f}")
            else:
                print(f"{metric}: {value}")

if __name__ == "__main__":
    main()