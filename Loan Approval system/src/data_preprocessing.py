"""
Data Preprocessing Module for Indian Loan Approval Prediction System

Handles:
- Loading data from CSV
- Stripping whitespace from columns and string values
- Missing value imputation
- Categorical encoding (Education, Employment, Loan Status)
- Feature engineering (Total Assets, Loan/Income ratios)
- Feature scaling
- Train/Test splitting
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import warnings
warnings.filterwarnings('ignore')


def load_data(filepath=None):
    """Load the loan dataset and clean column names."""
    if filepath is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        filepath = os.path.join(project_root, 'data', 'loan_data.csv')
    
    df = pd.read_csv(filepath)
    
    # Strip leading/trailing spaces from column names
    df.columns = df.columns.str.strip()
    
    # Strip spaces from string values
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].str.strip()
        
    print(f"[OK] Dataset loaded: {filepath}")
    print(f"   Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    return df


def handle_missing_values(df):
    """Handle any missing values."""
    df = df.copy()
    
    print("\n[INFO] Missing Values Before Imputation:")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        for col, count in missing.items():
            print(f"   {col}: {count} missing ({count/len(df)*100:.1f}%)")
    else:
        print("   No missing values found!")
        
    # Fallback to median for numeric, mode for categorical
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype == 'object':
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna(df[col].median())
    
    return df


def encode_categorical(df):
    """Encode categorical variables."""
    df = df.copy()
    
    # Binary encoding based on dataset values
    binary_mappings = {
        'education': {'Graduate': 1, 'Not Graduate': 0},
        'self_employed': {'Yes': 1, 'No': 0},
        'loan_status': {'Approved': 1, 'Rejected': 0}
    }
    
    for col, mapping in binary_mappings.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)
            
    print("[OK] Categorical variables encoded successfully!")
    return df


def feature_engineering(df):
    """
    Create features specific to Indian banking standards.
    """
    df = df.copy()
    
    # Total Asset Value
    asset_cols = ['residential_assets_value', 'commercial_assets_value', 
                  'luxury_assets_value', 'bank_asset_value']
    
    # Verify columns exist before summing
    existing_assets = [c for c in asset_cols if c in df.columns]
    if existing_assets:
        df['total_assets_value'] = df[existing_assets].sum(axis=1)
    
    # Financial Ratios
    if 'loan_amount' in df.columns and 'income_annum' in df.columns:
        # Loan to Annual Income Ratio (LTI)
        df['loan_to_income_ratio'] = df['loan_amount'] / (df['income_annum'] + 1)
        
    # Log transforms for highly skewed financial data
    financial_cols = ['income_annum', 'loan_amount', 'residential_assets_value', 
                      'commercial_assets_value', 'luxury_assets_value', 
                      'bank_asset_value', 'total_assets_value']
    
    for col in financial_cols:
        if col in df.columns:
            df[f'{col}_log'] = np.log1p(df[col].clip(lower=0)) # Ensure no negative values for log
            
    print("[OK] Feature engineering completed!")
    print(f"   Total features: {df.shape[1]}")
    return df


def prepare_data(df, target_col='loan_status', test_size=0.2, random_state=42):
    """Prepare data for training."""
    df = df.copy()
    
    # Drop Loan_ID
    if 'loan_id' in df.columns:
        df.drop('loan_id', axis=1, inplace=True)
        
    # Drop rows where target is NaN (shouldn't happen but safe)
    df.dropna(subset=[target_col], inplace=True)
    
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    feature_names = X.columns.tolist()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_names)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"\n[OK] Data prepared for training!")
    print(f"   Features: {len(feature_names)}")
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Testing set: {X_test.shape[0]} samples")
    
    return X_train, X_test, y_train, y_test, scaler, feature_names


def full_preprocessing_pipeline(filepath=None):
    """Run the complete pipeline."""
    print("=" * 60)
    print("  DATA PREPROCESSING PIPELINE")
    print("=" * 60)
    
    df = load_data(filepath)
    df = handle_missing_values(df)
    df = encode_categorical(df)
    df = feature_engineering(df)
    X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data(df)
    
    print("\n" + "=" * 60)
    print("  PREPROCESSING COMPLETE [OK]")
    print("=" * 60)
    
    return X_train, X_test, y_train, y_test, scaler, feature_names, df

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, feature_names, df = full_preprocessing_pipeline()
    print("\n[DATA] Processed Dataset Sample:")
    print(df.head().to_string())