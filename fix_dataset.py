#!/usr/bin/env python3
"""
Fix Dataset Cache Issues
-------------------------
This script clears corrupted cache files and rebuilds them
"""

import os
import shutil

def clear_cache():
    """Remove all cached files to force fresh download"""
    cache_dir = "model_cache"
    
    if os.path.exists(cache_dir):
        print("🗑️  Clearing corrupted cache files...")
        
        # List files to remove
        files_to_remove = [
            "sentences_wiki_20000.pkl",
            "sentences_chat_20000.pkl",
            "sentences_wiki_5000.pkl",
            "sentences_chat_5000.pkl",
        ]
        
        for filename in files_to_remove:
            filepath = os.path.join(cache_dir, filename)
            if os.path.exists(filepath):
                os.remove(filepath)
                print(f"   Removed: {filename}")
        
        print("✅ Cache cleared successfully!")
        print("\nNow restart the application and it will download fresh data.")
    else:
        print("No cache directory found.")

if __name__ == "__main__":
    print("="*50)
    print("Cache Cleanup Tool")
    print("="*50)
    
    clear_cache()
    
    print("\n" + "="*50)
    print("Next Steps:")
    print("="*50)
    print("1. Stop the Flask server (Ctrl+C)")
    print("2. Run: python start.py --quick")
    print("3. This will download fresh datasets and train")
    print("="*50)