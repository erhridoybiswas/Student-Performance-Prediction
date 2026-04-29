# Student Performance Prediction System

An end-to-end machine learning project that predicts student pass/fail based on academic and behavioral features. Built with modular, industry-grade code, synthetic data generation, and multiple model evaluation.

## Key Features
- Synthetic data simulated from realistic equations
- Exploratory Data Analysis with visualizations
- Feature engineering (study efficiency, study per attendance)
- Logistic Regression, Random Forest, and XGBoost with GridSearchCV tuning
- Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrices
- Virtual simulation to predict new student outcomes
- Clean, modular Python code organised into `src/`, `main.py`, `requirements.txt`

## Folder Structure
Student-Performance-Prediction/
├── data/ # Generated student_data.csv
├── notebooks/ # (optional) Jupyter notebooks
├── src/
│ ├── init.py
│ ├── data_generation.py
│ ├── preprocessing.py
│ └── model.py
├── models/ # Trained model and scaler
├── outputs/ # Plots: EDA, confusion matrices, ROC, feature importance
├── images/ # Screenshots for README
├── requirements.txt
├── main.py
└── README.md

## Installation & Usage
```bash
git clone https://github.com/your-username/Student-Performance-Prediction.git
cd Student-Performance-Prediction
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py

Results (Example)
Random Forest achieved ~92% accuracy on test data.

ROC curves and confusion matrices saved in outputs/.

Feature importance shows study_hours and attendance as top predictors.

Tech Stack
Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn, Joblib

Author
Hridoy Biswas