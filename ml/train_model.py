"""
ML Model Training Script

Purpose:
    Train a Random Forest classifier to predict risk levels (High/Medium/Low)
    based on historical defect patterns and sub-module characteristics.

What this script does:
    1. Load expanded synthetic dataset
    2. Preprocess data (encoding, feature extraction)
    3. Split into train/test sets
    4. Train Random Forest classifier
    5. Evaluate model performance
    6. Analyze feature importance
    7. Save model and encoders

What this script does NOT do:
    - Generate test cases
    - Make Pass/Fail decisions
    - Predict defects (only risk level)
    - Use autonomous agents
"""

import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

from utils.preprocessing import (
    preprocess_for_training,
    save_encoders,
    get_feature_names
)


def train_random_forest(X_train, y_train, random_state=42):
    """
    Train a Random Forest classifier.
    
    Random Forest parameters explained:
        n_estimators=100 → Number of trees in the forest
            More trees = more stable predictions, but slower training
            100 is a good balance for this dataset size
        
        max_depth=10 → Maximum depth of each tree
            Prevents overfitting (trees becoming too specific to training data)
            10 levels is deep enough to capture patterns but not memorize data
        
        min_samples_split=5 → Minimum samples required to split a node
            Prevents creating splits based on very few examples
            5 ensures we need at least 5 samples to make a decision
        
        min_samples_leaf=2 → Minimum samples required in a leaf node
            Prevents creating leaves with just 1 sample (overfitting)
            2 ensures each decision affects at least 2 data points
        
        random_state=42 → Seed for reproducibility
            Same seed = same model every time you train
            Important for testing and debugging
    
    Args:
        X_train: Training features
        y_train: Training labels
        random_state: Random seed for reproducibility
    
    Returns:
        Trained RandomForestClassifier model
    """
    
    print("\n" + "="*60)
    print("TRAINING RANDOM FOREST CLASSIFIER")
    print("="*60)
    
    print("\nModel configuration:")
    print("  - Algorithm: Random Forest")
    print("  - Number of trees: 100")
    print("  - Max depth: 10")
    print("  - Min samples split: 5")
    print("  - Min samples leaf: 2")
    
    # Initialize model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1  # Use all CPU cores for faster training
    )
    
    # Train model
    print("\nTraining model...")
    model.fit(X_train, y_train)
    print("✓ Training complete")
    
    return model


def evaluate_model(model, X_test, y_test, target_encoder):
    """
    Evaluate model performance on test set.
    
    Metrics explained:
        Accuracy → Percentage of correct predictions
            Example: 85% accuracy means 85 out of 100 predictions are correct
        
        Precision → Of all predicted High risk, how many were actually High?
            High precision = few false alarms
        
        Recall → Of all actual High risk items, how many did we catch?
            High recall = we don't miss risky items
        
        F1-Score → Balance between precision and recall
            Useful when classes are imbalanced
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels (true values)
        target_encoder: Encoder to convert numbers back to labels
    
    Returns:
        accuracy: Overall accuracy score
    """
    
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nOverall Accuracy: {accuracy:.2%}")
    print(f"  → {accuracy*100:.1f} out of 100 predictions are correct")
    
    # Detailed classification report
    print("\nDetailed Performance by Risk Level:")
    print("-" * 60)
    
    # Get class names
    class_names = target_encoder.classes_
    
    # Print classification report
    report = classification_report(
        y_test, 
        y_pred, 
        target_names=class_names,
        digits=3
    )
    print(report)
    
    # Confusion matrix
    print("\nConfusion Matrix:")
    print("-" * 60)
    cm = confusion_matrix(y_test, y_pred)
    
    # Create readable confusion matrix
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual {label}" for label in class_names],
        columns=[f"Predicted {label}" for label in class_names]
    )
    print(cm_df)
    
    # Interpretation help
    print("\nHow to read the confusion matrix:")
    print("  - Diagonal values (top-left to bottom-right) are CORRECT predictions")
    print("  - Off-diagonal values are MISCLASSIFICATIONS")
    print("  - Example: If 'Actual High' row shows 30 in 'Predicted Medium' column,")
    print("    it means 30 High-risk items were incorrectly predicted as Medium")
    
    return accuracy


def analyze_feature_importance(model, feature_names, target_encoder):
    """
    Analyze which features are most important for predicting risk.
    
    Feature importance explained:
        Random Forest calculates how much each feature contributes to predictions.
        Higher importance = feature is more useful for making decisions.
    
    Example:
        If Historical_Defect_Count has 35% importance, it means:
        - 35% of the model's decision-making relies on defect count
        - This feature is the strongest predictor of risk
    
    Args:
        model: Trained Random Forest model
        feature_names: List of feature column names
        target_encoder: Encoder for risk labels
    
    Returns:
        importance_df: DataFrame with features ranked by importance
    """
    
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*60)
    
    # Get feature importances from the model
    importances = model.feature_importances_
    
    # Create DataFrame for easy viewing
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    # Convert to percentage
    importance_df['Importance_Percent'] = (importance_df['Importance'] * 100).round(2)
    
    print("\nFeatures ranked by importance:")
    print("-" * 60)
    for idx, row in importance_df.iterrows():
        feature = row['Feature']
        importance_pct = row['Importance_Percent']
        
        # Create visual bar
        bar_length = int(importance_pct / 2)  # Scale down for display
        bar = "█" * bar_length
        
        print(f"{feature:30s} {importance_pct:5.2f}% {bar}")
    
    print("\nInterpretation:")
    print("  - Features at the top have the most influence on risk predictions")
    print("  - Historical_Defect_Count typically has highest importance")
    print("  - This tells testers which metrics to monitor most closely")
    
    return importance_df


def save_model(model, save_path='ml/model.pkl'):
    """
    Save trained model to disk.
    
    Why save the model:
        Training takes time. Once trained, we save it so we can:
        - Make predictions instantly without retraining
        - Use the same model across multiple prediction sessions
        - Deploy to production environments
    
    Args:
        model: Trained RandomForestClassifier
        save_path: Where to save the model file
    """
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Save model
    joblib.dump(model, save_path)
    print(f"\n✓ Model saved to: {save_path}")
    
    # Display file size
    file_size_mb = os.path.getsize(save_path) / (1024 * 1024)
    print(f"  File size: {file_size_mb:.2f} MB")


def main():
    """
    Main training pipeline.
    
    Orchestrates the entire training process:
        1. Load and preprocess data
        2. Split train/test
        3. Train model
        4. Evaluate performance
        5. Analyze features
        6. Save everything
    """
    
    print("\n" + "="*70)
    print("PREDICTIVE ASSURANCE - ML MODEL TRAINING")
    print("="*70)
    
    # Step 1: Define paths
    data_path = os.path.join('data', 'historical_data_500.csv')
    model_path = os.path.join('ml', 'model.pkl')
    
    # Check if data exists
    if not os.path.exists(data_path):
        print(f"\nERROR: Training data not found at {data_path}")
        print("Please run generate_synthetic_data.py first.")
        return
    
    # Step 2: Preprocess data
    print("\n[STEP 1/6] Data Preprocessing")
    print("-" * 70)
    X, y, encoders, target_encoder = preprocess_for_training(data_path)
    
    # Step 3: Split train/test
    print("\n[STEP 2/6] Train/Test Split")
    print("-" * 70)
    print("\nSplitting data into training (80%) and testing (20%) sets...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2,  # 20% for testing
        random_state=42,  # Reproducibility
        stratify=y  # Maintain class distribution in both sets
    )
    
    print(f"  Training set: {len(X_train)} samples")
    print(f"  Testing set:  {len(X_test)} samples")
    
    # Display class distribution
    print("\n  Risk distribution in training set:")
    train_dist = pd.Series(y_train).value_counts().sort_index()
    for encoded_val, count in train_dist.items():
        label = target_encoder.inverse_transform([encoded_val])[0]
        pct = (count / len(y_train)) * 100
        print(f"    {label}: {count} ({pct:.1f}%)")
    
    # Step 4: Train model
    print("\n[STEP 3/6] Model Training")
    print("-" * 70)
    model = train_random_forest(X_train, y_train)
    
    # Step 5: Evaluate model
    print("\n[STEP 4/6] Model Evaluation")
    print("-" * 70)
    accuracy = evaluate_model(model, X_test, y_test, target_encoder)
    
    # Step 6: Feature importance
    print("\n[STEP 5/6] Feature Importance Analysis")
    print("-" * 70)
    feature_names = get_feature_names()
    importance_df = analyze_feature_importance(model, feature_names, target_encoder)
    
    # Step 7: Save everything
    print("\n[STEP 6/6] Saving Model and Encoders")
    print("-" * 70)
    
    # Save model
    save_model(model, model_path)
    
    # Save encoders
    save_encoders(encoders, target_encoder, save_dir='ml')
    
    # Final summary
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    print(f"\n✓ Model accuracy: {accuracy:.2%}")
    print(f"✓ Model saved: {model_path}")
    print(f"✓ Encoders saved: ml/encoders.pkl, ml/target_encoder.pkl")
    print("\nThe model is ready for prediction.")
    print("Next step: Run predict_risk.py or launch the Streamlit app.")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()