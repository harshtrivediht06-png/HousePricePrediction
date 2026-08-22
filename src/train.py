# src/train.py
import joblib
from sklearn.metrics import mean_squared_error, r2_score
from src.preprocessing import load_and_preprocess_data
from models.model import build_model

def train():
    """
    Main training pipeline for the House Price Prediction model.
    Loads data, trains a Random Forest model, evaluates performance, 
    and saves the trained model artifacts.
    """
    # Define the relative path to our dataset
    data_path = "data/housing_data.csv"
    
    # Step 1: Data Preparation
    print("[1/4] Loading and preprocessing dataset...")
    # Unpacking the train/test sets and the scaler object from our preprocessing pipeline
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data(data_path)
    
    # Step 2: Model Initialization
    print("[2/4] Initializing model...")
    # Instantiating the Random Forest Regressor from our models module
    model = build_model()
    
    # Step 3: Model Training
    print("[3/4] Training Random Forest Regressor...")
    # Fitting the model to our scaled training data
    model.fit(X_train, y_train)
    
    # Step 4: Model Evaluation
    print("[4/4] Evaluating model performance...")
    # Generating predictions on the unseen test dataset
    predictions = model.predict(X_test)
    
    # Calculate Root Mean Squared Error (RMSE)
    # Note: Using ** 0.5 to calculate the square root since the 'squared=False' argument is deprecated in scikit-learn 1.4+
    rmse = mean_squared_error(y_test, predictions) ** 0.5 
    
    # Calculate R-squared (R2) score to measure how well the model explains the variance
    r2 = r2_score(y_test, predictions)
    
    # Display the evaluation metrics in a formatted output
    print("-" * 40)
    print("Model Performance:")
    print(f"  • Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"  • R² Score: {r2:.4f}")
    print("-" * 40)
    
    # Step 5: Save the Model and Scaler Artifacts
    # Using joblib to serialize (save) the model and scaler objects so they can be loaded later for predictions
    joblib.dump(model, "models/rf_house_price_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    print("Model and Scaler successfully saved to the /models directory.")

# Execution block: ensures train() only runs if this script is executed directly from the terminal
if __name__ == "__main__":
    train()
