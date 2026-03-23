import pandas as pd
import numpy as np
import os
import json

# --- CONFIGURATION ---
DATASET_PATH = "dataset/processed/traffic_15s.csv"  # Analyzing the best performer


def perform_eda(file_path):
    print(f"--- DEPTH DATA ANALYSIS: {file_path} ---")
    if not os.path.exists(file_path):
        print("Dataset not found. Run convert_data.py first.")
        return

    df = pd.read_csv(file_path)
    df.dropna(inplace=True)

    target_col = "class1" if "class1" in df.columns else df.columns[-1]

    # 1. Basic Stats
    print("\n1. DATASET OVERVIEW")
    print(f"Total Rows: {len(df)}")
    print(f"Total Features: {len(df.columns) - 1}")

    # 2. Class Distribution
    print("\n2. CLASS DISTRIBUTION")
    dist = df[target_col].value_counts()
    percent = df[target_col].value_counts(normalize=True) * 100
    for label, count in dist.items():
        print(f"  - {label:<15}: {count:>5} ({percent[label]:>5.2f}%)")

    # 3. Feature Range Analysis (Key Features)
    print("\n3. KEY FEATURE STATISTICS")
    key_features = ["duration", "flowBytesPerSecond", "flowPktsPerSecond"]
    existing_keys = [f for f in key_features if f in df.columns]
    if existing_keys:
        print(df[existing_keys].describe().T[["mean", "std", "min", "max"]])

    # 4. VPN vs NON-VPN Split (Simplified)
    print("\n4. TRAFFIC TYPE RECAP")
    vpn_count = df[target_col].str.contains("VPN", case=False).sum()
    non_vpn_count = len(df) - vpn_count
    print(f"  - VPN Traffic    : {vpn_count} ({vpn_count/len(df)*100:.2f}%)")
    print(f"  - Non-VPN Traffic: {non_vpn_count} ({non_vpn_count/len(df)*100:.2f}%)")

    # 5. Correlation with Target (Top 5 features)
    # Convert labels to codes for correlation check
    df_corr = df.copy()
    df_corr[target_col] = df_corr[target_col].astype("category").cat.codes
    correlations = df_corr.corr()[target_col].abs().sort_values(ascending=False)
    print("\n5. TOP 5 FEATURES CORRELATED WITH CLASS")
    print(correlations[1:6])


if __name__ == "__main__":
    perform_eda(DATASET_PATH)
