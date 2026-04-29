import numpy as np
import pandas as pd
import os

def generate_student_data(n_students=1000, random_seed=42):
    """
    Generate a synthetic student performance dataset.
    Returns a DataFrame.
    """
    np.random.seed(random_seed)
    
    # Features
    study_hours = np.random.normal(5, 2, n_students)         # hours per week
    attendance = np.random.normal(75, 15, n_students)        # percentage
    previous_scores = np.random.normal(60, 20, n_students)   # previous exam score
    assignments_completed = np.random.poisson(8, n_students) # out of 10
    parent_edu = np.random.choice([0,1,2,3], n_students, 
                                  p=[0.1, 0.3, 0.4, 0.2])   # 0:none,1:highschool,2:bachelor,3:master+
    extracurricular = np.random.binomial(1, 0.6, n_students) # 1:involved
    
    # Target: pass (1) or fail (0) based on logistic relationship with noise
    logit = (-2 + 0.4*study_hours + 0.03*attendance + 0.05*previous_scores +
             0.1*assignments_completed + 0.2*parent_edu + 0.1*extracurricular +
             np.random.normal(0, 0.5, n_students))
    pass_fail = (logit > 0).astype(int)
    
    df = pd.DataFrame({
        'study_hours': study_hours,
        'attendance': attendance,
        'previous_scores': previous_scores,
        'assignments_completed': assignments_completed,
        'parent_edu': parent_edu,
        'extracurricular': extracurricular,
        'pass': pass_fail
    })
    
    # Clip to realistic ranges
    df['study_hours'] = df['study_hours'].clip(1, 12)
    df['attendance'] = df['attendance'].clip(0, 100)
    df['previous_scores'] = df['previous_scores'].clip(0, 100)
    df['assignments_completed'] = df['assignments_completed'].clip(0, 10)
    
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/student_data.csv', index=False)
    print(f"Data generated and saved: {df.shape[0]} rows, {df.shape[1]} columns")
    return df