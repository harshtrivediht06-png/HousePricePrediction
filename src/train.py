# src/train.py
import joblib
from sklearn.metrics import mean_squared_error, r2_score
from src.preprocessing import load_and_preprocess_data
from models.model import build_model

def train():
    data_path = "data/housing_data.csv"
    
    print("[1/4] Loading and preprocessing dataset...")
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data(data_path)
    
    print("[2/4] Initializing model...")
    model = build_model()
    
    print("[3/4] Training Random Forest Regressor...")
    model.fit(X_train, y_train)
    
    print("[4/4] Evaluating model performance...")
    predictions = model.predict(X_test)
    rmse = mean_squared_error(y_test, predictions, squared=False)
    r2 = r2_score(y_test, predictions)
    
    print("-" * 40)
    print(f"Model Performance:")
    print(f"  • Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"  • R² Score: {r2:.4f}")
    print("-" * 40)
    
    # Save artifacts
    joblib.dump(model, "models/rf_house_price_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    print("Model and Scaler saved to /models directory.")

if __name__ == "__main__":
    train()
