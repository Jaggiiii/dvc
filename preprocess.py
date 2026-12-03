import os
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

params = yaml.safe_load(open("params.yaml"))["split"]

df = pd.read_csv("data/raw/house.csv").dropna().drop_duplicates()
train, test = train_test_split(df, test_size=params["test_size"], random_state=params["seed"])

os.makedirs("data/processed", exist_ok=True)
train.to_csv("data/processed/train.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)
print(f"Train: {len(train)} rows, Test: {len(test)} rows")
