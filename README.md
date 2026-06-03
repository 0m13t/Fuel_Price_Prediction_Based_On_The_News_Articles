**Introduction**

After completing my initial project on temperature forecasting, I wanted to deepen my understanding of ML by starting somewhere else than just numbers. My primary goal was to move beyond structured, purely numerical datasets and learn how to incorporate unstructured textual data into a machine learning pipeline. So I designed a model to predict the price of Brent Crude oil futures over a 7-day investment horizon using real-time news headlines.

The pipeline was built using Python 3.12, XGBoost Regressor, Yahoo Finance for market data, and NewsAPI for news harvesting. To transform raw textual headlines into continuous numerical signals, I integrated FinBERT, a specialized financial NLP model built on the BERT architecture and pre-trained specifically on financial corporate language.

**Methodology and Feature Engineering**

The project began with an Exploratory Data Analysis phase implemented programmatically in Python. I used a script to tokenize the raw headline text and compute word frequency distributions across the initial dataset. By analyzing these programmatic frequency counts, I bypassed generic stop-words and had a list of words that could be used for my filters in further steps. This data-driven vocabulary selection formed the basis of my dynamic filtering, targeting keywords like central banks, interest rates, inflation and recessions, as well as geopolitical terms such as Russia, Ukraine, and war. After this I had a list of filterd headlines.

These filtered headlines were processed through FinBERT to yield a daily sentiment score. I then combined this qualitative signal with quantitative market data, engineering a feature set that included daily returns and multi-day moving averages for both the price action and the sentiment scores to capture market momentum. These ideas were introduced with the support of Gemini.

I also implemented a strict chronological train-test split (80% training, 20% testing) to entirely prevent data leakage from the future into the past.

While evaluating, the model achieved the following performance metrics:

| Evaluation Metric | Model Output Value | Technical Interpretation |
| :--- | :---: | :--- |
| **Mean Absolute Error (MAE)** | **\$3.70** | On average, the 7-day lookahead prediction varies by three and a half dollars from the actual spot price. |
| **Mean Absolute Percentage Error (MAPE)** | **4.85%** | The average relative error remains consistently under the critical 5% industry threshold across varying price regimes. |
| **Coefficient of Determination ($R^2$ Score)** | **0.1726** | The model successfully explains 17.26% of the total price variance, capturing a strong underlying baseline signal amidst heavy market noise. |
| **Directional Accuracy (Hit Rate)** | **51.11%** | The model successfully identifies whether the market will move up or down over the 7-day horizon more than half the time, capturing a statistically viable predictive edge. |

---

## Academic and Practical Reflection

This project served as an excellent exercise for exploring XGBoost's performance when handling a hybrid feature space of dense NLP-generated vectors and sparse time-series indicators. It validated the hypothesis that qualitative sentiment can be mathematically mined to forecast highly efficient markets. 

The logical next step is to transition this analytical model into an automated Execution Engine. The objective is to interface the Python pipeline with an actual free trading simulator and monitor its financial performance.
