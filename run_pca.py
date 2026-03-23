import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os

# Configuration
DATASET_PATH = "dataset/processed/traffic_15s.csv"
OUTPUT_DIR = "visualizations"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Load data
df = pd.read_csv(DATASET_PATH)
target_col = "class1" if "class1" in df.columns else df.columns[-1]
X = df.drop(columns=[target_col])

# 1. Scale the data (PCA is sensitive to scale)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 2. Apply PCA
pca = PCA()
pca.fit(X_scaled)

# 3. Explained Variance Visualization
exp_var_pca = pca.explained_variance_ratio_
cum_sum_eigenvalues = np.cumsum(exp_var_pca)

plt.figure(figsize=(10, 6))
plt.bar(
    range(0, len(exp_var_pca)),
    exp_var_pca,
    alpha=0.5,
    align="center",
    label="Individual explained variance",
)
plt.step(
    range(0, len(cum_sum_eigenvalues)),
    cum_sum_eigenvalues,
    where="mid",
    label="Cumulative explained variance",
)
plt.ylabel("Explained variance ratio")
plt.xlabel("Principal component index")
plt.title("Explained Variance by Principal Components")
plt.legend(loc="best")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pca_variance.png"))
print(f"Variance graph saved: {OUTPUT_DIR}/pca_variance.png")

# 4. Feature Loadings (Importance)
# Let's look at the first 3 components
loadings = pd.DataFrame(
    pca.components_.T,
    columns=[f"PC{i+1}" for i in range(len(X.columns))],
    index=X.columns,
)

# Plot top contributing features for PC1
plt.figure(figsize=(10, 8))
pc1_loadings = loadings["PC1"].sort_values(ascending=False)
pc1_loadings.plot(kind="barh", color="salmon")
plt.title("Feature Contributions to Principal Component 1 (PC1)")
plt.xlabel("Loading Score")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pca_feature_loadings.png"))
print(f"Feature loadings graph saved: {OUTPUT_DIR}/pca_feature_loadings.png")

# 5. PCA Heatmap (Feature vs. Top Components)
num_pcs_to_show = 8  # Showing the components that explain 95% variance
plt.figure(figsize=(12, 10))
heatmap_data = loadings.iloc[:, :num_pcs_to_show]
plt.imshow(heatmap_data, cmap="RdBu", aspect="auto", interpolation="nearest")
plt.colorbar(label="Loading Score")
plt.xticks(range(num_pcs_to_show), heatmap_data.columns)
plt.yticks(range(len(heatmap_data.index)), heatmap_data.index)
plt.title("PCA Feature Loading Heatmap (PC1 - PC8)")
plt.xlabel("Principal Components")
plt.ylabel("Original Features")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pca_heatmap.png"))
print(f"PCA Heatmap saved: {OUTPUT_DIR}/pca_heatmap.png")

# Print top features for analysis
print("\nTop 5 Absolute Contributors to PC1:")
print(loadings["PC1"].abs().sort_values(ascending=False).head(5))

# Identify "Negative Effects" (Features with low variance contribution)
print("\nBottom 5 Absolute Contributors to PC1 (Least Impact):")
print(loadings["PC1"].abs().sort_values(ascending=True).head(5))
