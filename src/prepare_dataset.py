import json
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROBLEMS_FILE = PROCESSED_DIR / "problems_clean.csv"
USERS_FILE = PROCESSED_DIR / "users_clean.csv"
SUBMISSIONS_FILE = PROCESSED_DIR / "submissions_clean.csv"

USER_PROBLEM_OUTPUT = PROCESSED_DIR / "user_problem_dataset.csv"
CLASSIFICATION_OUTPUT = PROCESSED_DIR / "user_problem_model.csv"
CLUSTERING_OUTPUT = PROCESSED_DIR / "problem_clustering_dataset.csv"
FEATURE_CONFIG_OUTPUT = PROCESSED_DIR / "feature_columns.json"

NON_ATTEMPT_VERDICTS = {
    "TESTING",
    "SKIPPED",
    "REJECTED"
}

ID_COLUMNS = [
    "handle",
    "problem_contestId",
    "problem_index",
    "problem_name"
]

NUMERIC_FEATURES = [
    "user_rating",
    "problem_rating",
    "rating_difference"
]

PAIR_KEY = [
    "handle",
    "problem_contestId",
    "problem_index"
]


# ============================================================
# 2. LOAD AND VALIDATE INPUT DATA
# ============================================================

def read_csv_checked(file_path, required_columns):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {file_path.name}: "
            f"{missing_columns}"
        )

    return df


def load_cleaned_data():

    problems = read_csv_checked(
        PROBLEMS_FILE,
        [
            "contestId",
            "index",
            "name",
            "rating",
            "tags"
        ]
    )

    users = read_csv_checked(
        USERS_FILE,
        [
            "handle",
            "rating"
        ]
    )

    submissions = read_csv_checked(
        SUBMISSIONS_FILE,
        [
            "id",
            "handle",
            "verdict",
            "problem.contestId",
            "problem.index"
        ]
    )

    print("\nCleaned datasets loaded successfully.")

    print("Problems:", problems.shape)
    print("Users:", users.shape)
    print("Submissions:", submissions.shape)

    return problems, users, submissions


# ============================================================
# 3. PREPARE AND VALIDATE SOURCE DATA
# ============================================================

def validate_source_data(problems, users):

    if users["handle"].duplicated().any():
        raise ValueError(
            "Duplicate handles found in users dataset."
        )

    if problems.duplicated(
        subset=["contestId", "index"]
    ).any():
        raise ValueError(
            "Duplicate problem keys found in problems dataset."
        )

    problems = problems.copy()
    users = users.copy()

    problems["contestId"] = pd.to_numeric(
        problems["contestId"],
        errors="coerce"
    )

    problems = problems.dropna(
        subset=["contestId", "index"]
    )

    problems["contestId"] = problems[
        "contestId"
    ].astype("int64")

    users["handle"] = users["handle"].astype("string").str.strip()

    problems["index"] = (
        problems["index"].astype("string").str.strip()
    )

    problems["name"] = (
        problems["name"].astype("string").str.strip()
    )

    return problems, users


# ============================================================
# 4. PREPARE PROBLEM TAGS
# ============================================================

def parse_tags(tags):

    if pd.isna(tags) or str(tags).strip() == "":
        return []

    return [
        tag.strip()
        for tag in str(tags).split("|")
        if tag.strip()
    ]


def fit_tag_encoder(problems):

    tag_lists = problems["tags"].apply(parse_tags)

    encoder = MultiLabelBinarizer()

    encoder.fit(tag_lists)

    tag_columns = [
        f"tag_{tag}"
        for tag in encoder.classes_
    ]

    print("\nProblem tag vocabulary created.")
    print("Number of unique tags:", len(tag_columns))

    return encoder, tag_columns


def encode_tags(tag_series, encoder, tag_columns):

    tag_lists = tag_series.apply(parse_tags)

    encoded = encoder.transform(tag_lists)

    return pd.DataFrame(
        encoded,
        columns=tag_columns,
        index=tag_series.index
    )


# ============================================================
# 5. PREPARE UNIQUE USER-PROBLEM PAIRS
# ============================================================

def prepare_submissions(submissions):

    df = submissions.copy()

    original_count = len(df)

    # Remove rows with missing or invalid pair identifiers.

    df["problem.contestId"] = pd.to_numeric(
        df["problem.contestId"],
        errors="coerce"
    )

    df["handle"] = df["handle"].astype("string").str.strip()

    df["problem.index"] = (
        df["problem.index"].astype("string").str.strip()
    )

    valid_keys = (
        df["handle"].notna()
        & df["handle"].ne("")
        & df["problem.contestId"].notna()
        & df["problem.index"].notna()
        & df["problem.index"].ne("")
    )

    removed_keys = len(df) - valid_keys.sum()

    df = df.loc[valid_keys].copy()

    df["problem.contestId"] = (
        df["problem.contestId"].astype("int64")
    )

    # Missing verdicts cannot safely be labelled as failed attempts.

    valid_verdicts = (
        df["verdict"].notna()
        & df["verdict"].astype("string").str.strip().ne("")
    )

    removed_verdicts = len(df) - valid_verdicts.sum()

    df = df.loc[valid_verdicts].copy()

    df["verdict"] = (
        df["verdict"].astype("string").str.strip()
    )

    # Remove records that do not represent actual attempts.

    before_filter = len(df)

    df = df[
        ~df["verdict"].isin(NON_ATTEMPT_VERDICTS)
    ].copy()

    removed_non_attempts = before_filter - len(df)

    # An accepted submission means the problem was solved.

    df["is_accepted"] = df["verdict"].eq("OK").astype(int)

    # Create one row for each unique user-problem pair.

    pairs = (
    df.groupby(
        [
            "handle",
            "problem.contestId",
            "problem.index"
        ],
        as_index=False
    )
    .agg(
        solved=("is_accepted", "max")
    )
)

    pairs = pairs.rename(
       columns={
        "problem.contestId": "problem_contestId",
        "problem.index": "problem_index"
    }
)

    pairs["solved"] = pairs["solved"].astype(int)

    print("\nSubmission preparation completed.")
    print("Original submission rows:", original_count)
    print("Removed rows with invalid identifiers:", removed_keys)
    print("Removed rows with missing verdicts:", removed_verdicts)
    print("Removed non-attempt rows:", removed_non_attempts)
    print("Unique user-problem pairs:", len(pairs))

    return pairs


# ============================================================
# 6. BUILD THE FINAL USER-PROBLEM DATASET
# ============================================================

def build_user_problem_dataset(
    pairs,
    users,
    problems
):

    # Prepare user profile information.

    user_data = users[
        ["handle", "rating"]
    ].copy()

    user_data = user_data.rename(
        columns={
            "rating": "user_rating"
        }
    )

    # Prepare problem information.

    problem_data = problems[
        [
            "contestId",
            "index",
            "name",
            "rating",
            "tags"
        ]
    ].copy()

    problem_data = problem_data.rename(
        columns={
            "contestId": "problem_contestId",
            "index": "problem_index",
            "name": "problem_name",
            "rating": "problem_rating"
        }
    )

    problem_data["problem_contestId"] = (
        problem_data["problem_contestId"].astype("int64")
    )

    # Merge user ratings.

    dataset = pairs.merge(
        user_data,
        on="handle",
        how="left",
        validate="many_to_one"
    )

    # Merge problem information.

    before_problem_merge = len(dataset)

    dataset = dataset.merge(
        problem_data,
        on=["problem_contestId", "problem_index"],
        how="inner",
        validate="many_to_one"
    )

    missing_problems = (
        before_problem_merge - len(dataset)
    )

    print(
        "\nUser-problem pairs without matching problem metadata:",
        missing_problems
    )

    # Convert ratings to numeric values.

    dataset["user_rating"] = pd.to_numeric(
        dataset["user_rating"],
        errors="coerce"
    )

    dataset["problem_rating"] = pd.to_numeric(
        dataset["problem_rating"],
        errors="coerce"
    )

    # Calculate rating difference.

    dataset["rating_difference"] = (
        dataset["user_rating"] - dataset["problem_rating"]
    )

    dataset = dataset[
        ID_COLUMNS
        + NUMERIC_FEATURES
        + ["tags", "solved"]
    ]

    dataset = dataset.reset_index(drop=True)

    return dataset


# ============================================================
# 7. PREPARE CLASSIFICATION DATASET
#    LOGISTIC REGRESSION AND RANDOM FOREST
# ============================================================

def build_classification_dataset(
    user_problem,
    encoder,
    tag_columns
):

    # Keep only records with all required numeric features.

    dataset = user_problem.dropna(
        subset=NUMERIC_FEATURES
    ).copy()

    if dataset.empty:
        raise ValueError(
            "Classification dataset is empty after removing missing ratings."
        )

    # Convert problem tags into multi-hot encoded columns.

    encoded_tags = encode_tags(
        dataset["tags"],
        encoder,
        tag_columns
    )

    dataset = pd.concat(
        [
            dataset.drop(columns=["tags"]),
            encoded_tags
        ],
        axis=1
    )

    dataset = dataset.reset_index(drop=True)

    return dataset


# ============================================================
# 8. PREPARE PROBLEM CLUSTERING DATASET
#    K-MEANS
# ============================================================

def build_clustering_dataset(
    problems,
    encoder,
    tag_columns
):

    dataset = problems[
        [
            "contestId",
            "index",
            "name",
            "rating",
            "tags"
        ]
    ].copy()

    dataset = dataset.rename(
        columns={
            "contestId": "problem_contestId",
            "index": "problem_index",
            "name": "problem_name",
            "rating": "problem_rating"
        }
    )

    dataset["problem_rating"] = pd.to_numeric(
        dataset["problem_rating"],
        errors="coerce"
    )

    # K-Means requires complete numerical features.

    dataset = dataset.dropna(
        subset=["problem_rating"]
    ).copy()

    if dataset.empty:
        raise ValueError(
            "Clustering dataset is empty after removing missing problem ratings."
        )

    # Encode tags using the same encoder as classification.

    encoded_tags = encode_tags(
        dataset["tags"],
        encoder,
        tag_columns
    )

    dataset = pd.concat(
        [
            dataset.drop(columns=["tags"]),
            encoded_tags
        ],
        axis=1
    )

    dataset = dataset.reset_index(drop=True)

    return dataset


# ============================================================
# 9. CREATE FEATURE CONFIGURATION
# ============================================================

def create_feature_configuration(tag_columns):

    classification_features = (
        NUMERIC_FEATURES + tag_columns
    )

    clustering_features = (
        ["problem_rating"] + tag_columns
    )

    configuration = {
        "id_columns": ID_COLUMNS,
        "target": "solved",
        "numeric_features": NUMERIC_FEATURES,
        "tag_features": tag_columns,
        "classification_features": classification_features,
        "clustering_features": clustering_features
    }

    return configuration


# ============================================================
# 10. VALIDATE FINAL DATASETS
# ============================================================

def validate_final_datasets(
    user_problem,
    classification,
    clustering,
    configuration
):

    # Check unique user-problem pairs.

    if user_problem.duplicated(
        subset=PAIR_KEY
    ).any():
        raise ValueError(
            "Duplicate user-problem pairs found."
        )

    # Check target labels.

    if not set(user_problem["solved"].unique()).issubset({0, 1}):
        raise ValueError(
            "Invalid target values found."
        )

    if classification.empty:
        raise ValueError(
            "Classification dataset is empty."
        )

    if clustering.empty:
        raise ValueError(
            "Clustering dataset is empty."
        )

    # Both classes must be available for binary classification.

    classification_classes = set(
        classification["solved"].unique()
    )

    if classification_classes != {0, 1}:
        raise ValueError(
            "Classification dataset must contain both classes: 0 and 1. "
            f"Found: {classification_classes}"
        )

    # Classification features must not contain missing values.

    classification_features = configuration[
        "classification_features"
    ]

    if classification[classification_features].isna().any().any():
        raise ValueError(
            "Missing values found in classification features."
        )

    # Check feature column uniqueness.

    if len(classification_features) != len(
        set(classification_features)
    ):
        raise ValueError(
            "Duplicate classification feature names found."
        )

    clustering_features = configuration[
        "clustering_features"
    ]

    if len(clustering_features) != len(
        set(clustering_features)
    ):
        raise ValueError(
            "Duplicate clustering feature names found."
        )

    # Check configured columns exist.

    for column in classification_features:
        if column not in classification.columns:
            raise ValueError(
                f"Classification feature missing: {column}"
            )

    for column in clustering_features:
        if column not in clustering.columns:
            raise ValueError(
                f"Clustering feature missing: {column}"
            )

    # IDs and target must not be model features.

    forbidden_columns = set(
        ID_COLUMNS + ["solved"]
    )

    if forbidden_columns.intersection(
        classification_features
    ):
        raise ValueError(
            "Identifiers or target found in classification features."
        )

    if "problem_contestId" in clustering_features:
        raise ValueError(
            "Problem ID found in clustering features."
        )

    print("\nAll final dataset validations passed.")


# ============================================================
# 11. SAVE FINAL DATASETS
# ============================================================

def save_datasets(
    user_problem,
    classification,
    clustering,
    configuration
):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    user_problem.to_csv(
        USER_PROBLEM_OUTPUT,
        index=False,
        encoding="utf-8"
    )

    classification.to_csv(
        CLASSIFICATION_OUTPUT,
        index=False,
        encoding="utf-8"
    )

    clustering.to_csv(
        CLUSTERING_OUTPUT,
        index=False,
        encoding="utf-8"
    )

    with open(
        FEATURE_CONFIG_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4
        )

    print("\nAll final datasets saved successfully.")


# ============================================================
# 12. DISPLAY FINAL DATASET SUMMARY
# ============================================================

def display_summary(
    user_problem,
    classification,
    clustering,
    configuration
):

    print("\n" + "=" * 55)
    print("FINAL DATASET PREPARATION SUMMARY")
    print("=" * 55)

    print("\n1. USER-PROBLEM REFERENCE DATASET")
    print("Shape:", user_problem.shape)
    print(
        "Unique users:",
        user_problem["handle"].nunique()
    )
    print(
        "Unique user-problem pairs:",
        len(user_problem)
    )

    print("\n2. CLASSIFICATION DATASET")
    print("Shape:", classification.shape)
    print(
        "Classification features:",
        len(configuration["classification_features"])
    )
    print("\nTarget distribution:")
    print(
        classification["solved"].value_counts().sort_index()
    )

    print("\n3. CLUSTERING DATASET")
    print("Shape:", clustering.shape)
    print(
        "Clustering features:",
        len(configuration["clustering_features"])
    )

    print("\n4. FEATURE CONFIGURATION")
    print(
        "Tag features:",
        len(configuration["tag_features"])
    )

    print("\n5. OUTPUT FILES")
    print(USER_PROBLEM_OUTPUT)
    print(CLASSIFICATION_OUTPUT)
    print(CLUSTERING_OUTPUT)
    print(FEATURE_CONFIG_OUTPUT)

    print("\n" + "=" * 55)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 55)


# ============================================================
# 13. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 55)
    print("CF COACH - FINAL DATASET PREPARATION")
    print("=" * 55)

    problems, users, submissions = load_cleaned_data()

    problems, users = validate_source_data(
        problems,
        users
    )

    encoder, tag_columns = fit_tag_encoder(
        problems
    )

    pairs = prepare_submissions(
        submissions
    )

    user_problem = build_user_problem_dataset(
        pairs,
        users,
        problems
    )

    classification = build_classification_dataset(
        user_problem,
        encoder,
        tag_columns
    )

    clustering = build_clustering_dataset(
        problems,
        encoder,
        tag_columns
    )

    configuration = create_feature_configuration(
        tag_columns
    )

    validate_final_datasets(
        user_problem,
        classification,
        clustering,
        configuration
    )

    save_datasets(
        user_problem,
        classification,
        clustering,
        configuration
    )

    display_summary(
        user_problem,
        classification,
        clustering,
        configuration
    )


if __name__ == "__main__":

    main()