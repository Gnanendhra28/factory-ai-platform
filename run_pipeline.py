from src.data.cleaner import clean_data
from src.data.loader import load_data
from src.data.save_data import save_processed_data
from src.data.validator import validate_data
from src.features.engineer import create_features


print("=" * 60)
print("SMART FACTORY AI DATA PIPELINE")
print("=" * 60)

# Load
df = load_data()

# Validate
validate_data(df)

# Clean
df = clean_data(df)

# Feature Engineering
df = create_features(df)

# Save
save_processed_data(df)

print("\nPipeline Completed Successfully!")

print(df.head())
