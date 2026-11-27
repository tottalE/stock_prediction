# Predicting the Dow Jones from News Headlines and Macro Indicators

University team project (Convergence Software Project course), by Taehyun Kim and Jinju Ok.

We compared the 2008–2009 financial crisis with the 2020 COVID-19 crash. We labeled about 300,000 New York Times headlines as positive or negative with BERT, then combined the daily sentiment score with the USD/EUR exchange rate, the gold price and the previous day's Dow Jones close. An LSTM trained on 2008–2009 data then predicted the Dow Jones opening price for 2020.

Everything is in one Colab notebook: [`ConvergenceSW_Project_StockPrediction_EN.ipynb`](ConvergenceSW_Project_StockPrediction_EN.ipynb).

## Pipeline

| Step | What it does | Tools |
|---|---|---|
| 1. Crawl news | NYT Archive API, Business / World / U.S. sections, Aug 2008 – Dec 2009 and Jan – Dec 2020 | `requests` |
| 2. Preprocess | Drop missing rows; articles published after the 16:00 market close count toward the next day | `pandas` |
| 3. Sentiment labels | Fine-tune `bert-base-uncased` on IMDB reviews, then label every headline snippet 0 (negative) or 1 (positive) | `transformers`, TensorFlow |
| 4. Word analysis | Word clouds from raw word frequency and from tf-idf weights, for 2008 and 2020 separately | `nltk`, `scikit-learn`, `wordcloud` |
| 5. Macro data | Dow Jones (DJI), USD/EUR rate, gold price (USD, AM fix) | `FinanceDataReader` |
| 6. Dataset | Daily mean sentiment, min-max scaled, joined with the macro data on trading days | `pandas`, `scikit-learn` |
| 7. Prediction | 3-layer LSTM; input is a sliding window of 4 days, output is the next DJI opening price | Keras |

## Data

| Column | Meaning |
|---|---|
| `posneg` | Daily mean of the headline sentiment labels, min-max scaled |
| `exr` | USD/EUR exchange rate, open |
| `gold` | Gold price in USD (AM) |
| `Close_DJI` | Dow Jones close of the previous trading day |
| `DJI` | Dow Jones open (target) |

- Training set: 2008-08-01 to 2009-12-31, 352 trading days
- Test set: 2020-01-03 to 2020-12-31, 248 trading days

The raw CSV files were stored on Google Drive and are not included here.

## Models

**BERT sentiment classifier**
- `bert-base-uncased`, `TFBertForSequenceClassification`
- Adam, learning rate 2e-5, 1 epoch
- Validation accuracy on IMDB: 92.8%

**LSTM regressor**
- LSTM(10) → Dropout(0.1) → LSTM(20) → Dropout(0.2) → LSTM(30) → Dropout(0.3) → Dense(1)
- ReLU activations, MSE loss, Adam (learning rate 0.01), batch size 4
- EarlyStopping and ReduceLROnPlateau on validation loss (patience 10); training stopped at epoch 16
- We tried window sizes of 20, 10 and 5 days; smaller windows tracked the curve more closely

## Results

- The daily sentiment score did not track whether the Dow Jones went up or down. It stayed fairly flat while the index fell sharply in certain periods.
- The *spread* of the sentiment score did line up with volatility. 2020 scores were lower overall and varied more than in 2008–2009, and the index swung hardest in the periods where the scores varied most.
- The LSTM followed the shape of the real 2020 curve, but its values were far too low, because it had only seen 2008–2009 prices (roughly 6,500–11,800 points), while 2020 prices ranged from about 18,600 to 30,500. To compare the shapes, the final plot also shows the prediction shifted up by a constant 10,000 points.

## Limitations

- About 11 years separate the training and test periods. Inflation and long-term market growth put the 2020 prices outside the range the model was trained on, so it can show the trend but not the level. Normalizing the target (for example predicting daily returns) would fix most of this.
- The sentiment model was trained on movie reviews, not financial news, so its labels for economic headlines are only approximate.
- The previous day's close is the strongest input, so the LSTM leans heavily on it. We did not run an ablation to measure how much the news sentiment adds on its own.

## Running it

The notebook was written for Google Colab with a mounted Google Drive.

1. Install the extra packages (first cell): `transformers`, `finance-datareader`, `quandl`.
2. Get your own key from the [NYT Developer Portal](https://developer.nytimes.com/) and put it in `get_news()`.
3. Change the `/content/gdrive/My Drive/Convergence_SW_Project/...` paths to your own Drive folder.
4. BERT fine-tuning takes about 70 minutes for one epoch on a Colab GPU.
