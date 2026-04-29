"""
Student Performance Prediction System
Main script – orchestrates data generation, preprocessing, training, and simulation.
"""

import sys
import os

# Add src to path if running directly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_generation import generate_student_data
from src.preprocessing import perform_eda, preprocess_data
from src.model import train_and_evaluate
import joblib
import pandas as pd

def main():
    # Step 1: Generate synthetic data
    print("Step 1: Generating synthetic student data...")
    df = generate_student_data(n_students=1000)
    
    # Step 2: EDA
    print("\nStep 2: Performing Exploratory Data Analysis...")
    perform_eda(df)
    
    # Step 3: Preprocessing
    print("\nStep 3: Feature engineering and scaling...")
    X_train, X_test, y_train, y_test, scaler, numeric_cols, feature_names = preprocess_data(df)
    
    # Step 4: Model training & evaluation
    print("\nStep 4: Training models and evaluating...")
    results, best_model_name = train_and_evaluate(X_train, y_train, X_test, y_test, feature_names)
    
    # Step 5: Virtual simulation – predict a new student
    print("\nStep 5: Virtual Simulation – Predicting for a new student")
    new_student_data = {
        'study_hours': 3.0,
        'attendance': 60,
        'previous_scores': 40,
        'assignments_completed': 4,
        'parent_edu': 1,
        'extracurricular': 0,
        # derived features (must match training)
        'study_per_attend': 3.0 / (60/100),   # 5
        'score_efficiency': 40 * 4 / 10        # 16
    }
    new_student_df = pd.DataFrame([new_student_data])
    
    # Load scaler and model
    scaler_loaded = joblib.load('models/scaler.pkl')
    model_loaded = joblib.load('models/best_model.pkl')
    
    # Scale numeric columns
    new_student_scaled = new_student_df.copy()
    new_student_scaled[numeric_cols] = scaler_loaded.transform(new_student_df[numeric_cols])
    
    # Predict
    pred = model_loaded.predict(new_student_scaled)
    pred_proba = model_loaded.predict_proba(new_student_scaled)[0,1]
    print(f"Prediction: {'Pass' if pred[0]==1 else 'Fail'} "
          f"(probability of passing: {pred_proba:.2f})")
    
    # Save scaler (needed for inference)
    joblib.dump(scaler, 'models/scaler.pkl')
    
    print("\nPipeline complete! Check 'outputs/' for plots and 'models/' for saved files.")

if __name__ == "__main__":
    main()