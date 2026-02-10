#https://levelup.gitconnected.com/forecasting-crime-rates-with-time-series-analysis-9c0d7893011b

#!/usr/bin/env bash
set -e

CSV="tweets.csv"

python fl_tweet_roberta_fedavg.py \
  --csv_path "$CSV" \
  --text_col tweet \
  --label_col category \
  --model_name roberta-base \
  --max_len 128 \
  --num_clients 5 \
  --rounds 20 \
  --local_epochs 1 \
  --batch_size 16 \
  --lr 2e-5
