import json
import pickle
from pathlib import Path

import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

HISTORY_PATH = DATA_DIR / "user_problem_dataset.csv"
PROBLEMS_PATH = DATA_DIR / "problem_clusters.csv"
FEATURES_PATH = DATA_DIR / "feature_columns.json"
MODEL_PATH = BASE_DIR / "models" / "random_forest.pkl"


# Generate a consistent key for each problem
def problem_key(contest_id, problem_index):
    return str(int(float(contest_id))), str(problem_index).strip()


# Load configuration and datasets
with open(FEATURES_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

history = pd.read_csv(HISTORY_PATH)
problems = pd.read_csv(PROBLEMS_PATH)

feature_columns = config["classification_features"]
tag_columns = config["tag_features"]


# Ask user to select a handle
handles = sorted(history["handle"].dropna().astype(str).unique())

print("Available handles:")
print(", ".join(handles))

while True:
    requested_handle = input("\nEnter your Codeforces handle: ").strip()
    matched = [h for h in handles if h.lower() == requested_handle.lower()]

    if matched:
        handle = matched[0]
        break

    print("Handle not found. Please try again.")


# Get selected user's history
user_history = history[history["handle"].astype(str) == handle].copy()

user_rating = pd.to_numeric(
    user_history["user_rating"], errors="coerce"
).dropna().median()

if pd.isna(user_rating):
    raise ValueError("No rating available for this user.")


# Calculate solve rate for every topic
topic_totals = {}

for _, row in user_history.iterrows():
    if pd.isna(row["tags"]):
        continue

    tags = set(str(row["tags"]).split("|"))
    solved = int(row["solved"])

    for topic in tags:
        topic = topic.strip().replace(" ", "_")

        if topic:
            counts = topic_totals.setdefault(topic, [0, 0])
            counts[0] += 1
            counts[1] += solved


weak_topics = sorted(
    topic_totals,
    key=lambda topic: (
        topic_totals[topic][1] / topic_totals[topic][0],
        topic
    )
)[:3]

print(f"\nSelected user: {handle}")
print("Three weakest topics:")

for topic in weak_topics:
    attempted, solved = topic_totals[topic]
    rate = solved / attempted
    print(f"- {topic.replace('_', ' ')}: {rate:.1%}")


# Identify problems already attempted by the user
attempted_problems = {
    problem_key(row.problem_contestId, row.problem_index)
    for row in user_history.itertuples()
}

problems["_key"] = [
    problem_key(contest_id, index)
    for contest_id, index in zip(
        problems["problem_contestId"],
        problems["problem_index"]
    )
]

candidates = problems[
    ~problems["_key"].isin(attempted_problems)
].copy()


if candidates.empty:
    print("\nNo unattempted problems available.")
    raise SystemExit


# Prepare candidate features for Random Forest
missing_tags = [
    column for column in tag_columns
    if column not in candidates.columns
]

missing_features = [
    column for column in feature_columns
    if column not in candidates.columns
    and column not in {"user_rating", "rating_difference"}
]

if missing_tags or missing_features:
    raise ValueError(
        f"Missing model columns: {sorted(set(missing_tags + missing_features))}"
    )

candidates["user_rating"] = user_rating

candidates["rating_difference"] = (
    user_rating - candidates["problem_rating"]
)

candidates["problem_tags"] = candidates[tag_columns].apply(
    lambda row: [
        column[4:]
        for column in tag_columns
        if row[column] == 1
    ],
    axis=1
)

weak_topic_set = set(weak_topics)

candidates["topic_matches"] = candidates["problem_tags"].apply(
    lambda tags: sum(topic in weak_topic_set for topic in tags)
)


# Load trained Random Forest model
with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)


# Predict probability of solving each candidate
class_one_index = list(model.classes_).index(1)

candidates["solve_probability"] = model.predict_proba(
    candidates[feature_columns]
)[:, class_one_index]


# Rank problems by probability, weak topics and rating
candidates["probability_distance"] = (
    candidates["solve_probability"] - 0.60
).abs()

preferred = candidates["solve_probability"].between(0.40, 0.75)

candidates["outside_medium_probability"] = ~preferred

candidates["rating_outside_preferred_range"] = (
    ~candidates["problem_rating"].between(
        user_rating, user_rating + 200
    )
)

candidates["rating_distance"] = (
    candidates["problem_rating"] - user_rating
).abs()

if preferred.any():
    sort_columns = [
        "outside_medium_probability",
        "topic_matches",
        "rating_outside_preferred_range",
        "rating_distance",
        "probability_distance"
    ]
    ascending_order = [True, False, True, True, True]
else:
    sort_columns = [
        "probability_distance",
        "topic_matches",
        "rating_outside_preferred_range",
        "rating_distance"
    ]
    ascending_order = [True, False, True, True]

candidates = candidates.sort_values(
    sort_columns,
    ascending=ascending_order
).reset_index(drop=True)


# Select up to five problems from different clusters
chosen = []
used_clusters = set()

for index, row in candidates.iterrows():
    if row["cluster"] not in used_clusters:
        chosen.append(index)
        used_clusters.add(row["cluster"])

    if len(chosen) == 5:
        break


# Fill remaining positions if fewer than five clusters had candidates
for index in candidates.index:
    if len(chosen) == 5:
        break

    if index not in chosen:
        chosen.append(index)


# Display final recommendations
print("\nRecommended problems:")

for index in chosen:
    row = candidates.loc[index]

    tags = ", ".join(row["problem_tags"]) or "No tags listed"

    print(f"\n- {row['problem_name']} ({row['problem_rating']:.0f})")
    print(f"  Tags: {tags}")
    print(f"  Predicted solve probability: {row['solve_probability']:.1%}")
    print(f"  Cluster: {int(row['cluster'])}")

    contest_id = int(row["problem_contestId"])
    problem_index = row["problem_index"]

    print(
        f"  Link: https://codeforces.com/problemset/problem/"
        f"{contest_id}/{problem_index}"
    )