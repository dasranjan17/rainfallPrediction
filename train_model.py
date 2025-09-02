import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from joblib import dump
import os

# Load dataset
DATASET_PATH = 'rainfallDataset.csv'
if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"Dataset file '{DATASET_PATH}' not found. Please add it to the directory.")

df = pd.read_csv(DATASET_PATH)


# Use 'precip' as the target column for rainfall prediction
numeric_cols = df.select_dtypes(include=['number']).columns.drop('precip')
features = df[numeric_cols]
target = df['precip']

# Split data
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)
mse = mean_squared_error(y_test, predictions)
print(f"Model trained. Test MSE: {mse:.2f}")

# Save model
dump(model, 'rainfall_model.joblib')
print("Model saved as 'rainfall_model.joblib'.")
