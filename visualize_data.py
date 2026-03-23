import pandas as pd
import matplotlib.pyplot as plt
import os

# Configuration
DATASET_PATH = "dataset/processed/traffic_15s.csv"
OUTPUT_DIR = "visualizations"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Load data
df = pd.read_csv(DATASET_PATH)
target_col = "class1"

# 1. Class Distribution Bar Chart
plt.figure(figsize=(12, 8))
counts = df[target_col].value_counts()
counts.sort_values().plot(kind="barh", color="skyblue")
plt.title("Distribution of Traffic Classes (15s Timeframe)")
plt.xlabel("Count")
plt.ylabel("Class Label")
plt.grid(axis="x", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "class_distribution.png"))
print(f"Graph saved: {OUTPUT_DIR}/class_distribution.png")

# 2. VPN vs Non-VPN Pie Chart
vpn_count = df[target_col].str.contains("VPN", case=False).sum()
non_vpn_count = len(df) - vpn_count

plt.figure(figsize=(8, 8))
plt.pie(
    [vpn_count, non_vpn_count],
    labels=["VPN Traffic", "Non-VPN Traffic"],
    autopct="%1.1f%%",
    startangle=140,
    colors=["#ff9999", "#66b3ff"],
)
plt.title("VPN vs Non-VPN Traffic Split")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "vpn_vs_nonvpn.png"))
print(f"Graph saved: {OUTPUT_DIR}/vpn_vs_nonvpn.png")

# 3. Overall Feature-to-Feature Correlation Heatmap
plt.figure(figsize=(15, 12))
corr_matrix = df.drop(columns=[target_col]).corr()

plt.imshow(corr_matrix, cmap="coolwarm", aspect="auto", interpolation="nearest")
plt.colorbar(label="Correlation Coefficient")

# Add labels
plt.xticks(range(len(corr_matrix.columns)), corr_matrix.columns, rotation=90)
plt.yticks(range(len(corr_matrix.columns)), corr_matrix.columns)

# Add title
plt.title("Overall Feature-to-Feature Correlation Heatmap")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "feature_correlation.png"))
print(f"Graph saved: {OUTPUT_DIR}/feature_correlation.png")
