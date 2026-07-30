import pandas as pd
from database.connection import engine

# Load processed dataset
df = pd.read_csv("data/processed/processed_ai4i.csv")

print(f"Loaded {len(df)} records.")

# Insert into database
df.to_sql(name="sensor_data", con=engine, if_exists="append", index=False)

print("✅ Data inserted successfully!")
