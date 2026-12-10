import json
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "data" / "processed" / "problem_clustering_dataset.csv"
FEATURE_CONFIG_PATH = BASE_DIR / "data" / "processed" / "feature_columns.json"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "problem_clusters.csv"


# Load feature configuration
with open(FEATURE_CONFIG_PATH, "r", encoding="utf-8") as file:
    feature_config = json.load(file)


# Load clustering dataset
problem_data = pd.read_csv(DATASET_PATH)


# Select rating and tag features
feature_columns = feature_config["clustering_features"]
features = problem_data[feature_columns]


# Scale features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)


# Apply K-Means clustering
kmeans = KMeans(n_clusters=5, n_init=10, random_state=42)
problem_data["cluster"] = kmeans.fit_predict(scaled_features)


# Save clustering results
problem_data.to_csv(OUTPUT_PATH, index=False)


# Display results
print("Total problems clustered:", len(problem_data))
print("\nProblems in each cluster:")
print(problem_data["cluster"].value_counts().sort_index())