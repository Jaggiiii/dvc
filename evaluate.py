import json
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

model = joblib.load("models/model.pkl")
test = pd.read_csv("data/processed/test.csv")
X, y = test[["area", "bedrooms", "age"]], test["price"]

pred = model.predict(X)
metrics = {"r2": round(r2_score(y, pred), 4), "mae": round(mean_absolute_error(y, pred), 2)}

json.dump(metrics, open("metrics.json", "w"), indent=2)
print(metrics)
