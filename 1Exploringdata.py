import os
import pandas as pd
import kagglehub
from collections import Counter
import re

def analyze_word_frequency(file_path):
    
    df = pd.read_csv(file_path, usecols=['title'])
    
    stopwords = set([
        'the', 'to', 'in', 'of', 'and', 'a', 'for', 'on', 'with', 'is', 'at', 
        'by', 'from', 'up', 'about', 'as', 'into', 'over', 'after', 'new', 
        'after', 'out', 'off', 'it', 'an', 'be', 'how', 'why', 'what', 'who',
        'will', 'says', 'said', 'us', 'uk', 'world', 'year', 'years', 'first',
        'two', 'day', 'more', 'no', 'could', 'would', 'their', 'been', 'has', 'have'
    ])

    word_counter = Counter()
    
    for title in df['title'].dropna():
        clean_title = re.sub(r'[^\w\s]', '', str(title).lower())
        words = clean_title.split()
        
        filtered_words = [w for w in words if w not in stopwords and not w.isdigit() and len(w) > 2]
        
        word_counter.update(filtered_words)
        
    print(f"{'Rang':<6}{'Woord':<20}")
    print("-" * 50)
    
    for idx, (word, count) in enumerate(word_counter.most_common(50), 1):
        print(f"{idx:<6}{word:<20}{count:,}")

if __name__ == "__main__":
    download_dir = kagglehub.dataset_download("gpreda/bbc-news")
    FULL_CSV_PATH = os.path.join(download_dir, "bbc_news.csv")
    
    if os.path.exists(FULL_CSV_PATH):
        analyze_word_frequency(FULL_CSV_PATH)
    else:
        print("ERROR: Dataset not found.")