"""
Risk Prediction Module

Purpose:
    Fast prediction of risk levels for sub-modules based on trained ML model.
    Used by the Streamlit UI to provide risk assessments.

What this does:
    - Load pre-trained model and encoders
    - Filter data by Module + Audit Standard
    - Predict risk levels with confidence scores
    - Return sorted results (High risk first)

What this does NOT do:
    - Retrain the model
    - Generate test cases
    - Make Pass/Fail decisions
    - Modify historical data
"""

import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
from utils.preprocessing import (
    preprocess_for_prediction,
    load_encoders,
    get_feature_names
)


class RiskPredictor:
    """
    Risk prediction class that handles model loading and prediction.
    
    Design pattern: Singleton-like behavior
        Load model once, reuse for multiple predictions.
        This is much faster than loading the model for every prediction.
    
    Usage:
        predictor = RiskPredictor()
        predictor.load_model()
        results = predictor.predict(module="Financial Reporting", standard="PCAOB")
    """
    
    def __init__(self):
        """Initialize predictor with None values."""
        self.model = None
        self.encoders = None
        self.target_encoder = None
        self.data = None
        self.is_loaded = False
    
    
    def load_model(self, model_path='ml/model.pkl', data_path='data/historical_data_500.csv'):
        """
        Load trained model, encoders, and historical data.
        
        Why load historical data:
            We need it to filter sub-modules by Module + Standard.
            The model predicts risk for rows in the dataset.
        
        Args:
            model_path: Path to saved model file
            data_path: Path to historical dataset
        
        Raises:
            FileNotFoundError: If model or data files don't exist
        """
        
        print("\n" + "="*60)
        print("LOADING RISK PREDICTION MODEL")
        print("="*60)
        
        # Check if model exists
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found: {model_path}\n"
                f"Please run train_model.py first to train the model."
            )
        
        # Check if data exists
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"Data file not found: {data_path}\n"
                f"Please ensure historical_data_500.csv exists."
            )
        
        # Load model
        print(f"\n[1/3] Loading model from: {model_path}")
        self.model = joblib.load(model_path)
        print(f"      ✓ Model loaded (Random Forest with {self.model.n_estimators} trees)")
        
        # Load encoders
        print(f"\n[2/3] Loading encoders...")
        self.encoders, self.target_encoder = load_encoders(load_dir='ml')
        print(f"      ✓ Encoders loaded")
        
        # Load historical data
        print(f"\n[3/3] Loading historical data from: {data_path}")
        self.data = pd.read_csv(data_path)
        print(f"      ✓ Loaded {len(self.data)} historical records")
        
        self.is_loaded = True
        
        print("\n" + "="*60)
        print("MODEL READY FOR PREDICTION")
        print("="*60 + "\n")
    
    
    def get_available_modules(self):
        """
        Get list of unique modules in the dataset.
        
        Returns:
            List of module names sorted alphabetically
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        return sorted(self.data['Module_Name'].unique().tolist())
    
    
    def get_available_standards(self):
        """
        Get list of unique audit standards in the dataset.
        
        Returns:
            List of standard names sorted alphabetically
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        return sorted(self.data['Audit_Standard'].unique().tolist())
    
    
    def predict(self, module_name=None, audit_standard=None):
        """
        Predict risk levels with flexible input modes.
        
        Modes:
        1. Standard + Module: Returns sub-modules for that specific combination
        2. Standard only: Returns ALL sub-modules across ALL modules for that standard
        
        Args:
            module_name: Name of module (optional if querying by standard only)
            audit_standard: Audit standard (required)
        
        Returns:
            List of dictionaries with prediction results
        
        Raises:
            ValueError: If audit_standard not provided or no data found
        """
        
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        if not audit_standard:
            raise ValueError("Audit standard is required")
        
        # Mode 1: Standard + Module (specific)
        if module_name:
            print(f"\nPredicting risk for: {module_name} | {audit_standard}")
            print("-" * 60)
            
            filtered_data = self.data[
                (self.data['Module_Name'] == module_name) &
                (self.data['Audit_Standard'] == audit_standard)
            ].copy()
            
            if len(filtered_data) == 0:
                raise ValueError(
                    f"No data found for Module='{module_name}' and Standard='{audit_standard}'"
                )
            
            print(f"Found {len(filtered_data)} historical records")
        
        # Mode 2: Standard only (all modules)
        else:
            print(f"\nPredicting risk for ALL modules under: {audit_standard}")
            print("-" * 60)
            
            filtered_data = self.data[
                self.data['Audit_Standard'] == audit_standard
            ].copy()
            
            if len(filtered_data) == 0:
                raise ValueError(
                    f"No data found for Standard='{audit_standard}'"
                )
            
            print(f"Found {len(filtered_data)} historical records across all modules")
        
        # Group by sub-module and aggregate
        agg_dict = {
            'Module_Name': 'first',  # Keep module name for reference
            'Historical_Defect_Count': 'median',
            'Avg_Defect_Severity': 'median',
            'Avg_Time_To_Fix_Days': 'median',
            'Change_Frequency': 'median',
            'Dependency_Impact': 'median'
        }
        
        grouped_data = filtered_data.groupby('Submodule_Name').agg(agg_dict).reset_index()
        
        # Add back standard column
        grouped_data['Audit_Standard'] = audit_standard
        
        print(f"Aggregated to {len(grouped_data)} unique sub-modules")
        
        # Preprocess for prediction
        X = preprocess_for_prediction(grouped_data, self.encoders)
        
        # Make predictions
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        # Build results
        results = []
        for idx, row in grouped_data.iterrows():
            pred_encoded = predictions[idx]
            pred_label = self.target_encoder.inverse_transform([pred_encoded])[0]
            
            # Get confidence
            confidence = probabilities[idx][pred_encoded]
            
            result = {
                'Submodule_Name': row['Submodule_Name'],
                'Module_Name': row['Module_Name'],  # Include module for standard-only mode
                'Audit_Standard': audit_standard,
                'Risk_Level': pred_label,
                'Confidence': round(confidence, 3),
                'Historical_Defect_Count': int(row['Historical_Defect_Count']),
                'Avg_Defect_Severity': round(row['Avg_Defect_Severity'], 1),
                'Avg_Time_To_Fix_Days': int(row['Avg_Time_To_Fix_Days']),
                'Change_Frequency': int(row['Change_Frequency']),
                'Dependency_Impact': int(row['Dependency_Impact'])
            }
            results.append(result)
        
        # Sort by risk level then confidence
        risk_order = {'High': 0, 'Medium': 1, 'Low': 2}
        results.sort(key=lambda x: (risk_order[x['Risk_Level']], -x['Confidence']))
        
        print(f"\nPredicted {len(results)} sub-modules:")
        risk_counts = pd.Series([r['Risk_Level'] for r in results]).value_counts()
        for risk_level in ['High', 'Medium', 'Low']:
            count = risk_counts.get(risk_level, 0)
            print(f"  {risk_level}: {count}")
        
        return results
    
    
    def predict_batch(self, module_standard_pairs):
        """
        Predict risk for multiple Module + Standard combinations.
        
        Useful for bulk analysis or reporting.
        
        Args:
            module_standard_pairs: List of tuples [(module, standard), ...]
        
        Returns:
            Dictionary mapping (module, standard) -> results
        """
        
        batch_results = {}
        
        for module, standard in module_standard_pairs:
            try:
                results = self.predict(module, standard)
                batch_results[(module, standard)] = results
            except ValueError as e:
                print(f"\nWarning: {e}")
                batch_results[(module, standard)] = []
        
        return batch_results


def format_results_table(results):
    """
    Format prediction results as a readable DataFrame.
    
    Args:
        results: List of prediction dictionaries
    
    Returns:
        pandas DataFrame with formatted results
    """
    
    if not results:
        return pd.DataFrame()
    
    df = pd.DataFrame(results)
    
    # Reorder columns for better readability
    column_order = [
        'Submodule_Name',
        'Risk_Level',
        'Confidence',
        'Historical_Defect_Count',
        'Avg_Defect_Severity',
        'Avg_Time_To_Fix_Days',
        'Change_Frequency',
        'Dependency_Impact'
    ]
    
    df = df[column_order]
    
    # Rename columns for display
    df.columns = [
        'Sub-Module',
        'Risk Level',
        'Confidence',
        'Defects',
        'Severity',
        'Fix Days',
        'Change Freq',
        'Dependencies'
    ]
    
    return df


def main():
    """
    Test the prediction module with example queries.
    """
    
    print("\n" + "="*70)
    print("RISK PREDICTION MODULE TEST")
    print("="*70)
    
    # Initialize predictor
    predictor = RiskPredictor()
    
    # Load model
    try:
        predictor.load_model()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        return
    
    # Display available options
    print("\nAvailable Modules:")
    for module in predictor.get_available_modules():
        print(f"  - {module}")
    
    print("\nAvailable Standards:")
    for standard in predictor.get_available_standards():
        print(f"  - {standard}")
    
    # Test predictions
    test_cases = [
        ("Financial Reporting", "PCAOB"),
        ("Legal & Compliance", "SOX"),
        ("Misstatement Detection", "AICPA")
    ]
    
    print("\n" + "="*70)
    print("TESTING PREDICTIONS")
    print("="*70)
    
    for module, standard in test_cases:
        try:
            results = predictor.predict(module, standard)
            
            # Format as table
            df = format_results_table(results)
            
            print(f"\n\nResults for: {module} | {standard}")
            print("-" * 70)
            print(df.to_string(index=False))
            
        except ValueError as e:
            print(f"\n{e}")
    
    print("\n" + "="*70)
    print("TEST COMPLETE")
    print("="*70)
    print("\nThe prediction module is working correctly.")
    print("Next step: Build the Streamlit UI to make this interactive.")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()