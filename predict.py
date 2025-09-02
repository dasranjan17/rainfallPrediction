import pandas as pd
from joblib import load
import argparse
import os

parser = argparse.ArgumentParser(description='Predict rainfall using trained AI model.')
parser.add_argument('--input', required=True, help='Path to input CSV file with new data')
args = parser.parse_args()

MODEL_PATH = 'rainfall_model.joblib'
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Trained model '{MODEL_PATH}' not found. Please run train_model.py first.")

model = load(MODEL_PATH)
new_data = pd.read_csv(args.input)

# TODO: Replace with actual feature columns used in training
predictions = model.predict(new_data)

for i, pred in enumerate(predictions):
    print(f"Sample {i+1}: Predicted Rainfall = {pred:.2f}")
