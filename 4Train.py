import os
import pandas as pd
import numpy as np
import yfinance as yf
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score

def load_and_combine_data():
    if not os.path.exists("historical_sentiment.csv"):
        print("[Error] 'historical_sentiment.csv' missing")
        exit()

    df_sentiment = pd.read_csv("historical_sentiment.csv", index_col='Date', parse_dates=True)
    start_dt = df_sentiment.index.min()
    end_dt = df_sentiment.index.max()
    

    oil_data = yf.download("BZ=F", period="max", progress=False)
    
    if oil_data.empty:
        print("[Error] Live data not fetched")
        exit()
    

    if isinstance(oil_data.columns, pd.MultiIndex):
        oil_data.columns = oil_data.columns.get_level_values(0)
        
    df_prices = oil_data[['Close']].copy()
    df_prices.columns = ['oil_price']
    
    df_sentiment.index = df_sentiment.index.tz_localize(None)
    df_prices.index = df_prices.index.tz_localize(None)
    
    df_prices = df_prices.loc[start_dt:end_dt]
    

    df = df_prices.join(df_sentiment, how='inner')
    df['sentiment_score'] = df['sentiment_score'].fillna(0.0)
    
    return df

def engineer_features(df):
    df['oil_pct_change'] = df['oil_price'].pct_change()
    df['oil_3d_avg'] = df['oil_price'].rolling(window=3).mean()
    df['oil_7d_avg'] = df['oil_price'].rolling(window=7).mean()
    
    df['sentiment_3d_avg'] = df['sentiment_score'].rolling(window=3).mean()
    df['sentiment_7d_avg'] = df['sentiment_score'].rolling(window=7).mean()
    
    df['target_price_next_week'] = df['oil_price'].shift(-7)
    
    return df.dropna().copy()

def train_and_save_model(df):
    feature_columns = ['oil_price', 'sentiment_score', 'oil_pct_change', 'oil_3d_avg', 'oil_7d_avg', 'sentiment_3d_avg', 'sentiment_7d_avg']
    
    split_idx = int(len(df) * 0.8)
    train_data = df.iloc[:split_idx]
    test_data = df.iloc[split_idx:]
    
    X_train, y_train = train_data[feature_columns], train_data['target_price_next_week']
    X_test, y_test = test_data[feature_columns], test_data['target_price_next_week']
    
    print(f"Training dataset: {len(X_train)} days. Testing dataset (unseen future): {len(X_test)} days.")
    

    model = xgb.XGBRegressor(
        n_estimators=200, 
        learning_rate=0.04, 
        max_depth=4, 
        subsample=0.8,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, predictions)
    mape = mean_absolute_percentage_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    actual_diff = y_test.values - test_data['oil_price'].values
    pred_diff = predictions - test_data['oil_price'].values
    directional_acc = np.mean(np.sign(actual_diff) == np.sign(pred_diff))
    
    print(f"Mean Absolute Error (MAE) : ${mae:.2f}")
    print(f"Gemiddelde Fout (MAPE)     : {mape * 100:.2f}%")
    print(f"Verklarende Kracht (R²)    : {r2:.4f}")
    print(f"Richting Correct (Accuracy): {directional_acc * 100:.2f}%")
    
    model.save_model("petrol_xgboost_model.json")

if __name__ == "__main__":
    raw_df = load_and_combine_data()
    engineered_df = engineer_features(raw_df)
    train_and_save_model(engineered_df)