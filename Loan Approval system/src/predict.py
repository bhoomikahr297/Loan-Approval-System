import pandas as pd
import numpy as np
import os
import sys
import warnings
warnings.filterwarnings('ignore')

def predict_loan_approval(model, scaler, feature_names, applicant_data):
    """
    Predict loan approval.
    """
    df = pd.DataFrame([applicant_data])
    
    # Binary encoding
    binary_maps = {
        'education': {'Graduate': 1, 'Not Graduate': 0},
        'self_employed': {'Yes': 1, 'No': 0}
    }
    for col, mapping in binary_maps.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)
            
    # Feature Engineering
    asset_cols = ['residential_assets_value', 'commercial_assets_value', 
                  'luxury_assets_value', 'bank_asset_value']
    df['total_assets_value'] = df[asset_cols].sum(axis=1)
    
    if 'loan_amount' in df.columns and 'income_annum' in df.columns:
        df['loan_to_income_ratio'] = df['loan_amount'] / (df['income_annum'] + 1)
        
    # Log transforms
    financial_cols = ['income_annum', 'loan_amount', 'residential_assets_value', 
                      'commercial_assets_value', 'luxury_assets_value', 
                      'bank_asset_value', 'total_assets_value']
    for col in financial_cols:
        if col in df.columns:
            df[f'{col}_log'] = np.log1p(df[col].clip(lower=0))
            
    # Ensure features exist
    for feat in feature_names:
        if feat not in df.columns:
            df[feat] = 0
            
    df = df[feature_names]
    
    X = scaler.transform(df)
    prediction = model.predict(X)[0]
    
    confidence = None
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(X)[0]
        confidence = max(proba) * 100
        
    # Standardize output string
    status = "APPROVED" if prediction == 1 else "REJECTED"
    
    return {
        'status': status,
        'prediction': int(prediction),
        'confidence': confidence
    }

def get_sample_applicants():
    return [
        {
            'no_of_dependents': 2, 'education': 'Graduate', 'self_employed': 'No',
            'income_annum': 1200000, 'loan_amount': 5000000, 'loan_term': 20,
            'cibil_score': 750, 'residential_assets_value': 8000000, 
            'commercial_assets_value': 0, 'luxury_assets_value': 500000,
            'bank_asset_value': 1500000
        },
        {
            'no_of_dependents': 0, 'education': 'Not Graduate', 'self_employed': 'Yes',
            'income_annum': 400000, 'loan_amount': 3000000, 'loan_term': 15,
            'cibil_score': 550, 'residential_assets_value': 1000000, 
            'commercial_assets_value': 0, 'luxury_assets_value': 0,
            'bank_asset_value': 200000
        }
    ]

def run_predictions(model, scaler, feature_names):
    print("\n" + "=" * 60)
    print("  RUNNING SAMPLE PREDICTIONS")
    print("=" * 60)
    
    applicants = get_sample_applicants()
    for i, applicant in enumerate(applicants, 1):
        print(f"\n  --- Applicant {i} ---")
        result = predict_loan_approval(model, scaler, feature_names, applicant)
        
        for k, v in applicant.items():
            print(f"    {k}: {v}")
            
        print("-" * 40)
        status_text = "[OK] LOAN APPROVED" if result['status'] == 'APPROVED' else "[X] LOAN REJECTED"
        print(f"  Status: {status_text} (Confidence: {result['confidence']:.1f}%)")

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from data_preprocessing import full_preprocessing_pipeline
    from model_training import train_and_evaluate
    
    X_train, X_test, y_train, y_test, scaler, feature_names, df = full_preprocessing_pipeline()
    results = train_and_evaluate(X_train, X_test, y_train, y_test)
    best_name = max(results, key=lambda x: results[x]['accuracy'])
    
    print(f"\n  Using best model: {best_name}")
    run_predictions(results[best_name]['model'], scaler, feature_names)