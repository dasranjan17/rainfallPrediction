# Rainfall Prediction using AI

This project uses machine learning to predict rainfall based on historical data.
## Features
- Data preprocessing
- Model training (Random Forest)
- Prediction script for new data


## How to Use
1. Place your `rainfallDataset.csv` in the project directory.
2. Create and activate the Python virtual environment (Windows):
   ```powershell
   python -m venv venv-rp
   .\venv-rp\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Train the model:
   ```
   python train_model.py
   ```
5. Predict rainfall for new data:
   ```
   python predict.py --input new_data.csv
   ```

## Files
- `train_model.py`: Trains the AI model using the dataset.
- `predict.py`: Uses the trained model to predict rainfall for new input data.
- `requirements.txt`: Python dependencies.

## Requirements
- Python 3.8+
- pandas
- scikit-learn
- joblib
