import os
#FORCE SINGLE-THREADING BEFORE ANY OTHER IMPORTS (Prevents Mac Segfaults)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pandas as pd
import numpy as np
from transformers import pipeline
import torch
import kagglehub

# Restrict PyTorch CPU threads
torch.set_num_threads(1)

model_path = "./model_cache"
sentiment_analyzer = pipeline(
    "sentiment-analysis", 
    model="ProsusAI/finbert", 
    cache_dir=model_path
)

def sentiment_score(headlines):
    if not headlines or len(headlines) == 0:
        return 0.0
    
    results = sentiment_analyzer(headlines, batch_size=1)
    scores = []
    for res in results:
        label = res['label']
        confidence = res['score']
        if label == 'positive':
            scores.append(confidence)
        elif label == 'negative':
            scores.append(-confidence)
        else:
            scores.append(0.0)
    return np.mean(scores)

def process_historical_csv(file_path):
    
    df_raw = pd.read_csv(file_path, usecols=['title', 'pubDate'])
    
    total_rows = len(df_raw)
    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    print(f"Total number of raw headlines from BBC: {total_rows:,}")
    print(f"Raw CSV file size on disk: {file_size_mb:.2f} MB")
    
    keywords = ['war','gaza','russian','israel','oil', 'crude', 'opec', 'fuel', 'energy', 'gas', 'russia', 'ukraine', 'iran', 'strike', 'sanctions', 'prices', 'inflation', 'economy','trump','united states of america', 'united states']
    pattern = '|'.join(keywords)
    df_raw = df_raw[df_raw['title'].str.contains(pattern, case=False, na=False)].copy()
    
    print(f"Filtered dataset down to {len(df_raw):,} market-relevant headlines.")
    
    df_raw['clean_date'] = pd.to_datetime(df_raw['pubDate'], errors='coerce').dt.date
    df_raw = df_raw.dropna(subset=['clean_date', 'title'])
    
    grouped_news = df_raw.groupby('clean_date')['title'].apply(list).to_dict()
    
    daily_sentiment_results = {}
    total_days = len(grouped_news)
    
    print(f"Starting NLP processing for {total_days} unique news days...")
    
    for idx, (date, headlines) in enumerate(grouped_news.items(), 1):
        headlines_subset = headlines[:10] 
        
        day_score = sentiment_score(headlines_subset)
        daily_sentiment_results[date] = day_score
        
        if idx % 25 == 0 or idx == total_days:
            print(f"Progress: [{idx}/{total_days}] days analyzed...")
            
    df_output = pd.DataFrame.from_dict(daily_sentiment_results, orient='index', columns=['sentiment_score'])
    df_output.index.name = 'Date'
    
    output_filename = "historical_sentiment.csv"
    df_output.to_csv(output_filename)
    print(f"Cleaned sentiment weights saved as '{output_filename}' ({len(df_output)} rows).")

if __name__ == "__main__":
    
    download_dir = kagglehub.dataset_download("gpreda/bbc-news")
    print("Kagglehub download directory path:", download_dir)
    
    FULL_CSV_PATH = os.path.join(download_dir, "bbc_news.csv")
    
    if os.path.exists(FULL_CSV_PATH):
        process_historical_csv(FULL_CSV_PATH)
    else:
        print(f"ERROR: Downloaded folder exists, but could not find 'bbc_news.csv' inside.")