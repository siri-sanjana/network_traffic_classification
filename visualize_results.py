import json
import matplotlib.pyplot as plt
import numpy as np
import os

# Load results
RESULTS_FILE = "comparative_results.json"
OUTPUT_DIR = "visualizations"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

with open(RESULTS_FILE, "r") as f:
    data = json.load(f)

timeframes = list(data.keys())
models = list(data[timeframes[0]].keys())

# Set up the plot
fig, ax = plt.subplots(figsize=(12, 7))

x = np.arange(len(timeframes))
width = 0.2  # the width of the bars

for i, model in enumerate(models):
    accuracies = [data[tf][model]["accuracy"] for tf in timeframes]
    ax.bar(x + (i - 1.5) * width, accuracies, width, label=model)

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel("Accuracy (%)")
ax.set_title("Model Performance Comparison across Timeframes")
ax.set_xticks(x)
ax.set_xticklabels(timeframes)
ax.legend()
ax.set_ylim(0, 100)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"))
print(f"Graph saved to {OUTPUT_DIR}/model_comparison.png")
