import joblib
import pandas as pd

model = joblib.load("models/model.pkl")
house = pd.DataFrame([{"area": 1500, "bedrooms": 3, "age": 10}])
print(f"Predicted price: {model.predict(house)[0]:,.0f}")
