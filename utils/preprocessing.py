"""
Data Preprocessing Utilities

Purpose:
    Centralized preprocessing logic for both training and prediction.
    Ensures consistent encoding across the entire pipeline.

Key functions:
    - encode_categorical_columns: Convert text to numbers
    - prepare_features_and_target: Split X and y
    - save_encoders / load_encoders: Persist encoding mappings
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib
import os


def encode_categorical_columns(df, encoders=None, fit=True):
    """
    Encode categorical columns (text) into numeric values.
    
    Why encoding is needed:
        ML models require numeric input. We convert text like "PCAOB" 
        into numbers like 0, 1, 2, etc.
    
    Args:
        df: DataFrame with categorical columns
        encoders: Dictionary of pre-fitted LabelEncoders (for prediction)
        fit: If True, create new encoders (training). If False, use provided encoders (prediction)
    
    Returns:
        df_encoded: DataFrame with encoded columns
        encoders: Dictionary of LabelEncoders (to save for later use)
    
    Example:
        Training:
            df_train, encoders = encode_categorical_columns(df_train, fit=True)
            # encoders['Module_Name'] maps "Financial Reporting" → 0
        
        Prediction:
            df_pred, _ = encode_categorical_columns(df_pred, encoders=encoders, fit=False)
            # Uses the same mapping from training
    """
    
    df_encoded = df.copy()
    
    # Columns that need encoding
    categorical_cols = ['Module_Name', 'Submodule_Name', 'Audit_Standard']
    
    # Initialize encoders dictionary if fitting
    if fit:
        encoders = {}
    
    # Encode each categorical column
    for col in categorical_cols:
        if col in df_encoded.columns:
            if fit:
                # Training mode: create and fit new encoder
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col])
                encoders[col] = le
            else:
                # Prediction mode: use existing encoder
                if encoders and col in encoders:
                    le = encoders[col]
                    # Handle unseen categories gracefully
                    # If a new value appears that wasn't in training, map it to -1
                    df_encoded[col] = df_encoded[col].apply(
                        lambda x: le.transform([x])[0] if x in le.classes_ else -1
                    )
                else:
                    raise ValueError(f"Encoder for column '{col}' not found in provided encoders")
    
    return df_encoded, encoders


def encode_target_column(y, encoder=None, fit=True):
    """
    Encode the target column (Risk_Label) into numeric values.
    
    Mapping:
        High → 2
        Medium → 1
        Low → 0
    
    Args:
        y: Series or array of Risk_Label values
        encoder: Pre-fitted LabelEncoder (for prediction)
        fit: If True, create new encoder (training)
    
    Returns:
        y_encoded: Encoded target values
        encoder: LabelEncoder for the target
    """
    
    if fit:
        encoder = LabelEncoder()
        y_encoded = encoder.fit_transform(y)
    else:
        if encoder is None:
            raise ValueError("Encoder must be provided when fit=False")
        y_encoded = encoder.transform(y)
    
    return y_encoded, encoder


def prepare_features_and_target(df, include_target=True):
    """
    Split DataFrame into features (X) and target (y).
    
    Features (X):
        - Module_Name (encoded)
        - Submodule_Name (encoded)
        - Audit_Standard (encoded)
        - Historical_Defect_Count
        - Avg_Defect_Severity
        - Avg_Time_To_Fix_Days
        - Change_Frequency
        - Dependency_Impact
    
    Target (y):
        - Risk_Label (encoded: High=2, Medium=1, Low=0)
    
    Args:
        df: DataFrame with all columns
        include_target: If True, return both X and y. If False, return only X (for prediction)
    
    Returns:
        X: Feature DataFrame
        y: Target Series (if include_target=True)
    """
    
    # Define feature columns (everything except Risk_Label)
    feature_cols = [
        'Module_Name',
        'Submodule_Name', 
        'Audit_Standard',
        'Historical_Defect_Count',
        'Avg_Defect_Severity',
        'Avg_Time_To_Fix_Days',
        'Change_Frequency',
        'Dependency_Impact'
    ]
    
    # Extract features
    X = df[feature_cols].copy()
    
    # Extract target if needed
    if include_target:
        if 'Risk_Label' not in df.columns:
            raise ValueError("Risk_Label column not found in DataFrame")
        y = df['Risk_Label'].copy()
        return X, y
    else:
        return X


def save_encoders(encoders, target_encoder, save_dir='ml'):
    """
    Save LabelEncoders to disk for later use in prediction.
    
    Why save encoders:
        Prediction must use the EXACT SAME encoding as training.
        If training mapped "PCAOB" → 0, prediction must also map "PCAOB" → 0.
    
    Args:
        encoders: Dictionary of feature encoders
        target_encoder: Encoder for Risk_Label
        save_dir: Directory to save encoder files
    
    Saves:
        ml/encoders.pkl → Feature encoders
        ml/target_encoder.pkl → Target encoder
    """
    
    # Ensure directory exists
    os.makedirs(save_dir, exist_ok=True)
    
    # Save feature encoders
    encoders_path = os.path.join(save_dir, 'encoders.pkl')
    joblib.dump(encoders, encoders_path)
    print(f"Feature encoders saved to: {encoders_path}")
    
    # Save target encoder
    target_encoder_path = os.path.join(save_dir, 'target_encoder.pkl')
    joblib.dump(target_encoder, target_encoder_path)
    print(f"Target encoder saved to: {target_encoder_path}")


def load_encoders(load_dir='ml'):
    """
    Load saved LabelEncoders from disk.
    
    Used during prediction to ensure consistent encoding.
    
    Args:
        load_dir: Directory containing encoder files
    
    Returns:
        encoders: Dictionary of feature encoders
        target_encoder: Encoder for Risk_Label
    """
    
    # Load feature encoders
    encoders_path = os.path.join(load_dir, 'encoders.pkl')
    if not os.path.exists(encoders_path):
        raise FileNotFoundError(f"Encoders file not found: {encoders_path}")
    encoders = joblib.load(encoders_path)
    
    # Load target encoder
    target_encoder_path = os.path.join(load_dir, 'target_encoder.pkl')
    if not os.path.exists(target_encoder_path):
        raise FileNotFoundError(f"Target encoder file not found: {target_encoder_path}")
    target_encoder = joblib.load(target_encoder_path)
    
    return encoders, target_encoder


def get_feature_names():
    """
    Return the list of feature column names in the correct order.
    
    Why this matters:
        Features must be in the same order for training and prediction.
        This function provides the canonical ordering.
    
    Returns:
        List of feature column names
    """
    return [
        'Module_Name',
        'Submodule_Name',
        'Audit_Standard',
        'Historical_Defect_Count',
        'Avg_Defect_Severity',
        'Avg_Time_To_Fix_Days',
        'Change_Frequency',
        'Dependency_Impact'
    ]


def preprocess_for_training(csv_path):
    """
    Complete preprocessing pipeline for training.
    
    Steps:
        1. Load CSV
        2. Encode categorical columns
        3. Encode target column
        4. Split features and target
        5. Save encoders
    
    Args:
        csv_path: Path to training data CSV
    
    Returns:
        X: Feature matrix (numeric)
        y: Target vector (numeric)
        encoders: Feature encoders (to save)
        target_encoder: Target encoder (to save)
    """
    
    print("\n" + "="*60)
    print("PREPROCESSING FOR TRAINING")
    print("="*60)
    
    # Load data
    print(f"\n[1/4] Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"      Loaded {len(df)} rows")
    
    # Encode categorical features
    print(f"\n[2/4] Encoding categorical columns...")
    df_encoded, encoders = encode_categorical_columns(df, fit=True)
    print(f"      Encoded: Module_Name, Submodule_Name, Audit_Standard")
    
    # Split features and target
    print(f"\n[3/4] Splitting features and target...")
    X, y = prepare_features_and_target(df_encoded, include_target=True)
    print(f"      Features shape: {X.shape}")
    print(f"      Target shape: {y.shape}")
    
    # Encode target
    print(f"\n[4/4] Encoding target column (Risk_Label)...")
    y_encoded, target_encoder = encode_target_column(y, fit=True)
    print(f"      Target encoding: {dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_)))}")
    
    print("\n" + "="*60)
    print("PREPROCESSING COMPLETE")
    print("="*60)
    
    return X, y_encoded, encoders, target_encoder


def preprocess_for_prediction(df, encoders, target_encoder=None):
    """
    Complete preprocessing pipeline for prediction.
    
    Steps:
        1. Encode categorical columns using saved encoders
        2. Extract features (no target column needed)
    
    Args:
        df: DataFrame with new data
        encoders: Saved feature encoders from training
        target_encoder: Saved target encoder (optional, for validation)
    
    Returns:
        X: Feature matrix (numeric, ready for model.predict())
    """
    
    # Encode categorical features using saved encoders
    df_encoded, _ = encode_categorical_columns(df, encoders=encoders, fit=False)
    
    # Extract features
    X = prepare_features_and_target(df_encoded, include_target=False)
    
    return X


if __name__ == "__main__":
    """
    Test the preprocessing pipeline with the expanded dataset.
    """
    
    print("\n" + "="*70)
    print("PREPROCESSING UTILITY TEST")
    print("="*70)
    
    # Test with expanded dataset
    csv_path = os.path.join('data', 'historical_data_500.csv')
    
    if not os.path.exists(csv_path):
        print(f"\nERROR: File not found: {csv_path}")
        print("Please run generate_synthetic_data.py first to create the expanded dataset.")
        exit(1)
    
    # Run preprocessing
    X, y, encoders, target_encoder = preprocess_for_training(csv_path)
    
    # Display sample
    print("\n" + "="*70)
    print("SAMPLE PREPROCESSED DATA")
    print("="*70)
    print("\nFirst 5 rows of features (X):")
    print(X.head())
    print("\nFirst 10 target values (y):")
    print(y[:10])
    print("\nTarget value counts:")
    unique, counts = np.unique(y, return_counts=True)
    for val, count in zip(unique, counts):
        label = target_encoder.inverse_transform([val])[0]
        print(f"  {label} ({val}): {count}")
    
    print("\n" + "="*70)
    print("TEST COMPLETE")
    print("="*70)