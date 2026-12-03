import os
import numpy as np
import pandas as pd
import yaml

params = yaml.safe_load(open("params.yaml"))
rows = params["data"]["rows"]

rng = np.random.default_rng(0)
area = rng.integers(500, 3500, rows)
bedrooms = rng.integers(1, 6, rows)
age = rng.integers(0, 40, rows)
price = area * 120 + bedrooms * 15000 - age * 800 + rng.normal(0, 20000, rows)

os.makedirs("data/raw", exist_ok=True)
df = pd.DataFrame({"area": area, "bedrooms": bedrooms, "age": age, "price": price.round(0)})
df.to_csv("data/raw/house.csv", index=False)
print(f"Created data/raw/house.csv with {rows} rows")
