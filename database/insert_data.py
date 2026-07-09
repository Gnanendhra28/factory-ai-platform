import pandas as pd
from sqlalchemy import create_engine

# PostgreSQL Connection
DATABASE_URL = "postgresql://gnanendhrajoy@localhost/smartfactory"

engine = create_engine(DATABASE_URL)

# Load processed dataset
df = pd.read_csv("data/processed/processed_ai4i.csv")

print(f"Loaded {len(df)} records.")

# Insert into PostgreSQL
df.to_sql(
    name="sensor_data",
    con=engine,
    if_exists="append",
    index=False
)

print("✅ Data inserted successfully!")