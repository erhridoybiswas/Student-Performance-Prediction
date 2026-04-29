import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from sklearn.model_selection import GridSearchCV
import joblib
import os

def train_and_evaluate(X_train, y_train, X_test, y_test, feature_names):
    """
    Train Logistic Regression, Random Forest, XGBoost with tuning,
    evaluate, plot results, and save best model.
    Returns dictionary of results and best model name.
    """
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42),
        'XGBoost': XGBClassifier(eval_metric='logloss', random_state=42)
    }
    
    param_grids = {
        'Logistic Regression': {'C': [0.1, 1, 10]},
        'Random Forest': {'n_estimators': [50, 100], 'max_depth': [None, 5, 10]},
        'XGBoost': {'n_estimators': [50, 100], 'learning_rate': [0.01, 0.1]}
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        grid = GridSearchCV(model, param_grids[name], cv=5, scoring='accuracy', n_jobs=-1)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        
        # Predictions
        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)[:,1] if hasattr(best_model, "predict_proba") else best_model.decision_function(X_test)
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)
        
        results[name] = {
            'model': best_model,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'roc_auc': roc_auc,
            'y_test': y_test,
            'y_pred': y_pred,
            'y_proba': y_proba
        }
        
        print(f"Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}, ROC-AUC: {roc_auc:.4f}")
        print(classification_report(y_test, y_pred, target_names=['Fail', 'Pass']))
        
        # Confusion matrix
        plt.figure()
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Fail','Pass'], yticklabels=['Fail','Pass'])
        plt.title(f'{name} - Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.savefig(f'outputs/{name.replace(" ", "_").lower()}_confusion_matrix.png')
        plt.show()
    
    # ROC Curves comparison
    plt.figure(figsize=(8,6))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(res['y_test'], res['y_proba'])
        plt.plot(fpr, tpr, label=f"{name} (AUC = {res['roc_auc']:.2f})")
    plt.plot([0,1], [0,1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend()
    plt.savefig('outputs/roc_comparison.png')
    plt.show()
    
    # Feature Importance from Random Forest
    best_rf = results['Random Forest']['model']
    importances = best_rf.feature_importances_
    plt.figure(figsize=(10,6))
    sns.barplot(x=importances, y=feature_names)
    plt.title('Random Forest Feature Importance')
    plt.xlabel('Importance')
    plt.savefig('outputs/feature_importance.png')
    plt.show()
    
    # Save best model
    best_model_name = max(results, key=lambda x: results[x]['accuracy'])
    best_model = results[best_model_name]['model']
    joblib.dump(best_model, 'models/best_model.pkl')
    print(f"\nBest model '{best_model_name}' saved with accuracy {results[best_model_name]['accuracy']:.4f}")
    
    return results, best_model_name