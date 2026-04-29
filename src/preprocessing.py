import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import warnings
warnings.filterwarnings('ignore')

def perform_eda(df):
    """Generate and save EDA plots."""
    os.makedirs('outputs', exist_ok=True)
    
    print("\nBasic Statistics:")
    print(df.describe())
    print("\nMissing values:", df.isnull().sum().sum())
    
    # Distribution of features
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    sns.histplot(df['study_hours'], kde=True, ax=axes[0,0], color='skyblue')
    axes[0,0].set_title('Study Hours Distribution')
    sns.histplot(df['attendance'], kde=True, ax=axes[0,1], color='salmon')
    axes[0,1].set_title('Attendance Distribution')
    sns.histplot(df['previous_scores'], kde=True, ax=axes[0,2], color='green')
    axes[0,2].set_title('Previous Scores Distribution')
    sns.countplot(x='parent_edu', data=df, ax=axes[1,0])
    axes[1,0].set_title('Parent Education')
    sns.countplot(x='extracurricular', data=df, ax=axes[1,1])
    axes[1,1].set_title('Extracurricular Participation')
    sns.countplot(x='pass', data=df, ax=axes[1,2])
    axes[1,2].set_title('Target: Pass (1) vs Fail (0)')
    plt.tight_layout()
    plt.savefig('outputs/eda_distributions.png')
    plt.show()
    
    # Correlation heatmap
    plt.figure(figsize=(8,6))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Feature Correlation Matrix')
    plt.savefig('outputs/correlation_heatmap.png')
    plt.show()

def feature_engineering(df):
    """Create new features and return updated DataFrame."""
    df['study_per_attend'] = df['study_hours'] / (df['attendance'] / 100)
    df['score_efficiency'] = df['previous_scores'] * df['assignments_completed'] / 10
    return df

def preprocess_data(df):
    """
    Split data, scale numeric features, and return (X_train, X_test, y_train, y_test, scaler, numeric_cols)
    """
    # Feature engineering
    df = feature_engineering(df)
    
    # Separate features and target
    X = df.drop('pass', axis=1)
    y = df['pass']
    
    # Train/test split (stratify to maintain class balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale numeric features
    scaler = StandardScaler()
    numeric_cols = ['study_hours', 'attendance', 'previous_scores',
                    'assignments_completed', 'study_per_attend', 'score_efficiency']
    
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])
    
    print("Preprocessing complete.")
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, numeric_cols, X.columns.tolist()