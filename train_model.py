import pandas as pd
import numpy as np
import pickle
import json
import os
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
INPUT_DIR = "dataset/processed"
TIMEFRAMES = [15, 30, 60, 120]
OUTPUT_FILE = "comparative_results.json"


def train_and_evaluate(dataset_path):
    print(f"\nTraining on: {dataset_path}")
    df = pd.read_csv(dataset_path)
    df.dropna(inplace=True)

    target_col = "class1" if "class1" in df.columns else df.columns[-1]
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # Apply PCA - Keep 95% of variance
    pca = PCA(n_components=0.95, random_state=42)
    X_train_pca = pca.fit_transform(X_train_sc)
    X_test_pca = pca.transform(X_test_sc)

    print(f"  - PCA reduced features from {X.shape[1]} to {X_train_pca.shape[1]}")

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
        "KNN (k=14)": KNeighborsClassifier(n_neighbors=14, n_jobs=-1),
        "Linear SVM (VPN Binary)": LinearSVC(max_iter=3000, random_state=42),
        "MLP (DL)": MLPClassifier(
            hidden_layer_sizes=(256, 128, 64), max_iter=300, random_state=42
        ),
    }

    results = {}
    for name, model in models.items():
        print(f"  - Training {name}...")
        try:
            # Shift SVM to Binary labels
            if "SVM" in name:
                y_train_curr = y_train.str.contains("VPN", case=False).astype(int)
                y_test_curr = y_test.str.contains("VPN", case=False).astype(int)
            else:
                y_train_curr = y_train
                y_test_curr = y_test

            # Random Forest usually performs well on raw or scaled,
            # but we will use PCA for consistency across all models now.
            if name == "Random Forest":
                # For RF, we still use scaled data but can also use PCA
                model.fit(X_train_pca, y_train_curr)
                y_pred = model.predict(X_test_pca)
            else:
                model.fit(X_train_pca, y_train_curr)
                y_pred = model.predict(X_test_pca)

            acc = accuracy_score(y_test_curr, y_pred)
            f1 = f1_score(y_test_curr, y_pred, average="weighted")
            results[name] = {"accuracy": round(acc * 100, 2), "f1": round(f1 * 100, 2)}
        except Exception as e:
            print(f"    Error training {name}: {e}")
            results[name] = {"accuracy": 0, "f1": 0}

    return results


all_results = {}
for tf in TIMEFRAMES:
    dataset_path = f"{INPUT_DIR}/traffic_{tf}s.csv"
    if os.path.exists(dataset_path):
        all_results[f"{tf}s"] = train_and_evaluate(dataset_path)

# Save results
with open(OUTPUT_FILE, "w") as f:
    json.dump(all_results, f, indent=2)

print("\n" + "=" * 50)
print("COMPARATIVE PERFORMANCE TABLE")
print("=" * 50)
header = f"{'Dataset':<10} | {'Model':<20} | {'Acc (%)':>8} | {'F1 (%)':>8}"
print(header)
print("-" * len(header))

flat_results = []
for dataset, models in all_results.items():
    for model_name, metrics in models.items():
        flat_results.append(
            {
                "Dataset": dataset,
                "Model": model_name,
                "Accuracy": metrics["accuracy"],
                "F1": metrics["f1"],
            }
        )

# Sort by accuracy to find best easily
flat_results.sort(key=lambda x: x["Accuracy"], reverse=True)

for r in flat_results:
    print(
        f"{r['Dataset']:<10} | {r['Model']:<20} | {r['Accuracy']:>8.2f} | {r['F1']:>8.2f}"
    )

best = flat_results[0]
print("\n" + "=" * 50)
print(f"BEST PERFORMANCE: {best['Model']} on {best['Dataset']}")
print(f"Accuracy: {best['Accuracy']}% | F1: {best['F1']}%")
print("=" * 50)
