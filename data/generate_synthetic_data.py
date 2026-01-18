"""
Synthetic Dataset Expansion Script

Purpose:
    Expands the base historical_data.csv (~39 rows) to ~500 rows by simulating
    multiple historical observations of the same sub-modules with controlled variation.

Why this approach:
    Real audit systems accumulate multiple observations of the same sub-modules over time.
    This script mirrors that behavior without inventing new modules or sub-modules.

What it does NOT do:
    - Create new module names
    - Create new sub-module names
    - Use external synthetic data libraries
    - Generate unrealistic variation
"""

import pandas as pd
import numpy as np
import os

# Set random seed for reproducibility
np.random.seed(42)


def apply_controlled_variation(value, variation_percent=0.15, min_val=1, max_val=None):
    """
    Apply small random variation to a numeric value.
    
    Args:
        value: Original value
        variation_percent: Maximum percentage variation (default 15%)
        min_val: Minimum allowed value
        max_val: Maximum allowed value (optional)
    
    Returns:
        Value with controlled random variation applied
    
    Example:
        If value=10 and variation_percent=0.15:
        - Variation range: 10 ± 1.5 = [8.5, 11.5]
        - Might return: 9, 10, 11
    """
    variation = value * variation_percent
    noise = np.random.uniform(-variation, variation)
    new_value = value + noise
    
    # Apply bounds
    new_value = max(new_value, min_val)
    if max_val is not None:
        new_value = min(new_value, max_val)
    
    return new_value


def determine_risk_label(row):
    """
    Determine risk label based on feature values.
    
    Risk Logic:
        HIGH: defects >= 12 OR severity >= 4.0 OR fix_days >= 8 OR dependency >= 7
        LOW: defects < 5 AND severity < 2.5 AND fix_days < 4 AND dependency < 5
        MEDIUM: Everything else
    
    Args:
        row: DataFrame row with risk features
    
    Returns:
        'High', 'Medium', or 'Low'
    """
    defects = row['Historical_Defect_Count']
    severity = row['Avg_Defect_Severity']
    fix_days = row['Avg_Time_To_Fix_Days']
    dependency = row['Dependency_Impact']
    
    # High risk conditions
    if defects >= 12 or severity >= 4.0 or fix_days >= 8 or dependency >= 7:
        return 'High'
    
    # Low risk conditions
    if defects < 5 and severity < 2.5 and fix_days < 4 and dependency < 5:
        return 'Low'
    
    # Everything else is medium
    return 'Medium'


def expand_dataset(input_path, output_path, target_rows=500):
    """
    Expand base dataset to target number of rows with controlled variation.
    
    Process:
        1. Load base dataset
        2. Calculate how many copies of each row we need
        3. For each row, create multiple variations
        4. Apply controlled numeric variation
        5. Recalculate risk labels
        6. Shuffle and save
    
    Args:
        input_path: Path to base CSV file
        output_path: Path to save expanded CSV
        target_rows: Approximate target row count
    """
    
    print("=" * 60)
    print("SYNTHETIC DATASET EXPANSION")
    print("=" * 60)
    
    # Load base dataset
    print(f"\n[1/6] Loading base dataset from: {input_path}")
    df_base = pd.read_csv(input_path)
    base_rows = len(df_base)
    print(f"      Base dataset contains {base_rows} rows")
    
    # Calculate expansion factor
    expansion_factor = int(np.ceil(target_rows / base_rows))
    print(f"\n[2/6] Expansion factor: {expansion_factor}x")
    print(f"      Each base row will generate ~{expansion_factor} variations")
    
    # Create expanded dataset
    print(f"\n[3/6] Generating variations...")
    expanded_rows = []
    
    for _, row in df_base.iterrows():
        # Keep original row as-is
        expanded_rows.append(row.to_dict())
        
        # Create variations (expansion_factor - 1 because we already added the original)
        for i in range(expansion_factor - 1):
            varied_row = row.copy()
            
            # Apply variation to numeric columns only
            varied_row['Historical_Defect_Count'] = int(round(
                apply_controlled_variation(row['Historical_Defect_Count'], 
                                          variation_percent=0.20, 
                                          min_val=1, 
                                          max_val=30)
            ))
            
            varied_row['Avg_Defect_Severity'] = round(
                apply_controlled_variation(row['Avg_Defect_Severity'], 
                                          variation_percent=0.15, 
                                          min_val=1.0, 
                                          max_val=5.0),
                1
            )
            
            varied_row['Avg_Time_To_Fix_Days'] = int(round(
                apply_controlled_variation(row['Avg_Time_To_Fix_Days'], 
                                          variation_percent=0.20, 
                                          min_val=1, 
                                          max_val=15)
            ))
            
            varied_row['Change_Frequency'] = int(round(
                apply_controlled_variation(row['Change_Frequency'], 
                                          variation_percent=0.15, 
                                          min_val=1, 
                                          max_val=10)
            ))
            
            varied_row['Dependency_Impact'] = int(round(
                apply_controlled_variation(row['Dependency_Impact'], 
                                          variation_percent=0.15, 
                                          min_val=1, 
                                          max_val=10)
            ))
            
            # Recalculate risk label based on new values
            varied_row['Risk_Label'] = determine_risk_label(varied_row)
            
            expanded_rows.append(varied_row.to_dict())
    
    # Create DataFrame from expanded rows
    df_expanded = pd.DataFrame(expanded_rows)
    
    print(f"      Generated {len(df_expanded)} total rows")
    
    # Shuffle to mix variations
    print(f"\n[4/6] Shuffling dataset...")
    df_expanded = df_expanded.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Display statistics
    print(f"\n[5/6] Dataset statistics:")
    print(f"      Total rows: {len(df_expanded)}")
    print(f"      Unique modules: {df_expanded['Module_Name'].nunique()}")
    print(f"      Unique sub-modules: {df_expanded['Submodule_Name'].nunique()}")
    print(f"      Unique standards: {df_expanded['Audit_Standard'].nunique()}")
    print(f"\n      Risk distribution:")
    risk_counts = df_expanded['Risk_Label'].value_counts()
    for risk_level, count in risk_counts.items():
        percentage = (count / len(df_expanded)) * 100
        print(f"        {risk_level}: {count} ({percentage:.1f}%)")
    
    # Save expanded dataset
    print(f"\n[6/6] Saving expanded dataset to: {output_path}")
    df_expanded.to_csv(output_path, index=False)
    print(f"      ✓ Saved successfully")
    
    print("\n" + "=" * 60)
    print("EXPANSION COMPLETE")
    print("=" * 60)
    print(f"\nOriginal dataset: {base_rows} rows")
    print(f"Expanded dataset: {len(df_expanded)} rows")
    print(f"Expansion ratio: {len(df_expanded) / base_rows:.1f}x")
    print("\nThe expanded dataset simulates multiple historical observations")
    print("of the same sub-modules, which mirrors real audit system behavior.")
    print("=" * 60)


if __name__ == "__main__":
    # Define paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_csv = os.path.join(script_dir, "historical_data.csv")
    output_csv = os.path.join(script_dir, "historical_data_500.csv")
    
    # Check if base dataset exists
    if not os.path.exists(input_csv):
        print(f"ERROR: Base dataset not found at {input_csv}")
        print("Please ensure historical_data.csv exists in the data/ folder.")
        exit(1)
    
    # Run expansion
    expand_dataset(input_csv, output_csv, target_rows=500)