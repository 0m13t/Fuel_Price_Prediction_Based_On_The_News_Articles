import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pandas as pd
import numpy as np
from transformers import pipeline
import torch
import requests
from datetime import datetime, timedelta

torch.set_num_threads(1)

# --- CONFIGURATIE ---
NEWS_API_KEY = "apikey"
MODEL_PATH = "petrol_xgboost_model.json"
CSV_PATH = "historical_sentiment.csv"
# --------------------

sentiment_analyzer = pipeline("sentiment-analysis", model="ProsusAI/finbert", cache_dir="./model_cache")

def get_sentiment(headlines):
    if not headlines:
        return 0.0
    results = sentiment_analyzer(headlines, batch_size=1)
    return np.mean([res['score'] if res['label'] == 'positive' else -res['score'] if res['label'] == 'negative' else 0.0 for res in results])

def fetch_past_30_days_news(api_key):
    vanaf_datum = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
    macro_query = "(oil OR crude OR opec OR energy OR inflation OR 'interest rates' OR fed OR 'red sea' OR sanctions OR recession)"
    url = f"https://newsapi.org/v2/everything?q={macro_query}&from={vanaf_datum}&language=en&sortBy=publishedAt&pageSize=100&apiKey={api_key}"
    
    try:
        response = requests.get(url)
        data = response.json()
        if data.get("status") != "ok":
            print(f"[Error] NewsAPI: {data.get('message')}")
            return {}
        
        grouped_news = {}
        expanded_keywords = ['oil', 'crude', 'opec', 'fuel', 'energy', 'gas', 'russia', 'ukraine', 'prices', 'inflation', 'fed', 'recession', 'brent']
        
        for a in data.get("articles", []):
            if a.get("title") and a.get("publishedAt"):
                datum_str = a["publishedAt"][:10]
                titel = a["title"]
                if any(kw in titel.lower() for kw in expanded_keywords):
                    grouped_news.setdefault(datum_str, []).append(titel)
        return grouped_news
    except Exception as e:
        print(f"[Error] Netwerkor NewsAPI: {e}")
        return {}

if __name__ == "__main__":
    if not os.path.exists(CSV_PATH):
        print(f"[Error] {CSV_PATH} not found.")
        exit()
        
    df_hist = pd.read_csv(CSV_PATH, index_col=0)
    df_hist.index = pd.to_datetime(df_hist.index).strftime('%Y-%m-%d')
    
    nieuwe_headlines_per_dag = fetch_past_30_days_news(NEWS_API_KEY)
    if not nieuwe_headlines_per_dag:
        exit()
        
    nieuwe_rijen = {}
    for datum, headlines in nieuwe_headlines_per_dag.items():
        if datum not in df_hist.index:
            nieuwe_rijen[datum] = get_sentiment(headlines[:10])
        
    if nieuwe_rijen:
        df_nieuwe_rijen = pd.DataFrame.from_dict(nieuwe_rijen, orient='index', columns=['sentiment_score'])
        df_nieuwe_rijen.index.name = 'Date'
        
        df_totaal = pd.concat([df_hist, df_nieuwe_rijen])
        df_totaal.index = pd.to_datetime(df_totaal.index)
        df_totaal = df_totaal.sort_index()
        df_totaal.index = df_totaal.index.strftime('%Y-%m-%d')
        
        df_totaal.to_csv(CSV_PATH)
        print(f"Now {len(df_totaal)} days.")