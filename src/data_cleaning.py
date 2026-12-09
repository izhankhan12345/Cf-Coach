import json
from pathlib import Path

import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = BASE_DIR / "data" / "raw" / "raw_data.json"
INTERIM_DIR = BASE_DIR / "data" / "interim"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

pd.set_option("display.max_rows", 100)


# ==========================================
# LOAD RAW JSON
# ==========================================

def load_raw():

    with open(RAW_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# ==========================================
# BUILD DATAFRAMES
# ==========================================

def build_frames(data):

    problems = data["problems"]["result"]["problems"]
    users = data["users"]["result"]

    problems_frame = pd.DataFrame(problems)
    user_frame = pd.DataFrame(users)

    # Add the handle to every submission, then flatten nested
    # dictionaries (problem, author) into separate columns,
    # e.g. problem.rating, problem.tags, author.participantType
    submission_records = []

    for handle, user_submissions in data["submissions"].items():
        for submission in user_submissions:
            record = submission.copy()
            record["handle"] = handle
            submission_records.append(record)

    submissions_frame = pd.json_normalize(submission_records)

    return problems_frame, user_frame, submissions_frame


# ==========================================
# SAVE INTERIM CSV FILES
# ==========================================

def tags_to_text(series):

    # CSV cannot store lists, so tags are joined with "|"
    # Example: ["dp", "math"] -> "dp|math"
    return series.apply(
        lambda tags: "|".join(tags) if isinstance(tags, list) else tags
    )


def save_interim(problems_frame, user_frame, submissions_frame):

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    problems_out = problems_frame.copy()
    problems_out["tags"] = tags_to_text(problems_out["tags"])

    submissions_out = submissions_frame.copy()
    submissions_out["problem.tags"] = tags_to_text(
        submissions_out["problem.tags"]
    )

    # author.members is a list of dictionaries we do not need
    submissions_out = submissions_out.drop(
        columns=["author.members"], errors="ignore"
    )

    problems_out.to_csv(
        INTERIM_DIR / "problems_raw.csv",
        index=False, encoding="utf-8"
    )

    user_frame.to_csv(
        INTERIM_DIR / "users_raw.csv",
        index=False, encoding="utf-8"
    )

    submissions_out.to_csv(
        INTERIM_DIR / "submissions_raw.csv",
        index=False, encoding="utf-8"
    )

    print("\nInterim CSV files saved in:", INTERIM_DIR)


# ==========================================
# EDA REPORTS
# ==========================================

def show_structure(data):

    print("Main keys:", list(data.keys()))
    print("Collection complete:", data.get("collection_complete"))

    print("\nNumber of problems:",
          len(data["problems"]["result"]["problems"]))
    print("Number of users:", len(data["users"]["result"]))
    print("Number of users with submissions:", len(data["submissions"]))


def show_columns_and_shapes(problems_frame, user_frame, submissions_frame):

    print("\n========== PROBLEMS COLUMNS ==========")
    print(problems_frame.columns.tolist())

    print("\n========== USERS COLUMNS ==========")
    print(user_frame.columns.tolist())

    print("\n========== SUBMISSIONS COLUMNS ==========")
    print(submissions_frame.columns.tolist())

    print("\n========== DATASET SHAPES ==========")
    print("Problems:", problems_frame.shape)
    print("Users:", user_frame.shape)
    print("Submissions:", submissions_frame.shape)


def show_data_types(problems_frame, user_frame, submissions_frame):

    print("\n========== DATA TYPES ==========")

    problems_frame.info()
    user_frame.info()
    submissions_frame.info()


def show_missing_values(problems_frame, user_frame, submissions_frame):

    print("\n========== MISSING VALUES ==========")

    print("Problems:\n", problems_frame.isnull().sum())
    print("\nUsers:\n", user_frame.isnull().sum())
    print("\nSubmissions:\n", submissions_frame.isnull().sum())


def show_duplicates(problems_frame, user_frame, submissions_frame):

    print("\n========== DUPLICATES ==========")

    # Lists cannot be compared directly, so convert tags to tuples
    problems_check = problems_frame.copy()
    problems_check["tags"] = problems_check["tags"].apply(
        lambda x: tuple(x) if isinstance(x, list) else x
    )

    print("Problems (full row):", problems_check.duplicated().sum())

    # A problem is identified by contestId + index
    print(
        "Problems (contestId + index):",
        problems_frame.duplicated(subset=["contestId", "index"]).sum()
    )

    print("Users (full row):", user_frame.duplicated().sum())

    # Every submission has a unique id, so check the id itself
    print(
        "Submissions (same id):",
        submissions_frame["id"].duplicated().sum()
    )


def show_rating_statistics(problems_frame, user_frame):

    print("\n========== PROBLEM RATING STATISTICS ==========")
    print(problems_frame["rating"].describe())
    print("Problems with no rating:", problems_frame["rating"].isnull().sum())

    print("\n========== USER RATING STATISTICS ==========")
    print(user_frame["rating"].describe())


def show_verdicts(submissions_frame):

    print("\n========== SUBMISSION VERDICT DISTRIBUTION ==========")
    print(submissions_frame["verdict"].value_counts(dropna=False))


def show_cleaning_checks(problems_frame, submissions_frame):

    print("\n========== CHECKS BEFORE CLEANING ==========")

    # Submissions whose problem has no rating (e.g. gym contests)
    no_rating = submissions_frame["problem.rating"].isnull().sum()
    print("Submissions with no problem rating:", no_rating)

    # Submissions whose problem is not in the problemset at all
    known = set(zip(problems_frame["contestId"], problems_frame["index"]))
    pairs = zip(
        submissions_frame["problem.contestId"],
        submissions_frame["problem.index"]
    )
    not_in_problemset = sum(1 for pair in pairs if pair not in known)
    print("Submissions to problems not in problemset:", not_in_problemset)

    print("\nParticipant types:")
    print(submissions_frame["author.participantType"].value_counts())

    print("\nSubmissions per user:")
    print(submissions_frame["handle"].value_counts().describe())


# ==========================================
# DATA CLEANING
# ==========================================

def clean_problems(problems_frame):

    print("\n========== CLEANING PROBLEMS ==========")

    # Create a copy to preserve original data
    cleaned = problems_frame.copy()

    # Remove unnecessary columns
    cleaned = cleaned.drop(
        columns=["points", "type"],
        errors="ignore"
    )

    # Remove duplicate problems using their unique identifiers
    cleaned = cleaned.drop_duplicates(
        subset=["contestId", "index"]
    )

    # Standardize text columns
    cleaned["name"] = cleaned["name"].str.strip()
    cleaned["index"] = cleaned["index"].str.strip()

    # Convert tags into pipe-separated strings
    cleaned["tags"] = cleaned["tags"].apply(
        lambda tags: "|".join(tags) if isinstance(tags, list) else tags
    )

    # Reset index
    cleaned = cleaned.reset_index(drop=True)

    print("Original shape:", problems_frame.shape)
    print("Cleaned shape:", cleaned.shape)
    print("Missing ratings preserved:", cleaned["rating"].isnull().sum())

    return cleaned


def clean_users(user_frame):

    print("\n========== CLEANING USERS ==========")

    # Create a copy
    cleaned = user_frame.copy()

    # Keep only relevant user information
    useful_columns = [
        "handle",
        "rating",
        "rank",
        "maxRating",
        "maxRank"
    ]

    cleaned = cleaned[useful_columns].copy()

    # Remove duplicate users using their handle
    cleaned = cleaned.drop_duplicates(
        subset=["handle"]
    )

    # Standardize text columns
    cleaned["handle"] = cleaned["handle"].str.strip()
    cleaned["rank"] = cleaned["rank"].str.strip()
    cleaned["maxRank"] = cleaned["maxRank"].str.strip()

    # Reset index
    cleaned = cleaned.reset_index(drop=True)

    print("Original shape:", user_frame.shape)
    print("Cleaned shape:", cleaned.shape)

    return cleaned


def clean_submissions(submissions_frame):

    print("\n========== CLEANING SUBMISSIONS ==========")

    # Create a copy
    cleaned = submissions_frame.copy()

    # Keep only relevant submission information
    useful_columns = [
        "id",
        "handle",
        "verdict",
        "problem.contestId",
        "problem.index",
        "problem.name",
        "problem.rating",
        "problem.tags",
        "programmingLanguage",
        "creationTimeSeconds",
        "author.participantType"
    ]

    cleaned = cleaned[useful_columns].copy()

    # Remove duplicate submissions using submission ID
    cleaned = cleaned.drop_duplicates(
        subset=["id"]
    )

    # Standardize text columns
    text_columns = [
        "handle",
        "verdict",
        "problem.index",
        "problem.name",
        "programmingLanguage",
        "author.participantType"
    ]

    for column in text_columns:
        cleaned[column] = cleaned[column].str.strip()

    # Convert problem tags into pipe-separated strings
    cleaned["problem.tags"] = cleaned["problem.tags"].apply(
        lambda tags: "|".join(tags) if isinstance(tags, list) else tags
    )

    # Reset index
    cleaned = cleaned.reset_index(drop=True)

    print("Original shape:", submissions_frame.shape)
    print("Cleaned shape:", cleaned.shape)
    print(
        "Submissions with missing problem ratings:",
        cleaned["problem.rating"].isnull().sum()
    )

    return cleaned


# ==========================================
# SAVE CLEANED CSV FILES
# ==========================================

def save_cleaned(problems_clean, users_clean, submissions_clean):

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    problems_clean.to_csv(
        PROCESSED_DIR / "problems_clean.csv",
        index=False,
        encoding="utf-8"
    )

    users_clean.to_csv(
        PROCESSED_DIR / "users_clean.csv",
        index=False,
        encoding="utf-8"
    )

    submissions_clean.to_csv(
        PROCESSED_DIR / "submissions_clean.csv",
        index=False,
        encoding="utf-8"
    )

    print("\n========== CLEANED FILES SAVED ==========")
    print("Problems:", PROCESSED_DIR / "problems_clean.csv")
    print("Users:", PROCESSED_DIR / "users_clean.csv")
    print("Submissions:", PROCESSED_DIR / "submissions_clean.csv")


# ==========================================
# MAIN
# ==========================================

def main():

    data = load_raw()

    show_structure(data)

    problems_frame, user_frame, submissions_frame = build_frames(data)

    # Save original extracted data
    save_interim(
        problems_frame,
        user_frame,
        submissions_frame
    )

    # Initial EDA
    show_columns_and_shapes(
        problems_frame,
        user_frame,
        submissions_frame
    )

    show_data_types(
        problems_frame,
        user_frame,
        submissions_frame
    )

    show_missing_values(
        problems_frame,
        user_frame,
        submissions_frame
    )

    show_duplicates(
        problems_frame,
        user_frame,
        submissions_frame
    )

    show_rating_statistics(
        problems_frame,
        user_frame
    )

    show_verdicts(submissions_frame)

    show_cleaning_checks(
        problems_frame,
        submissions_frame
    )

    # Cleaning
    problems_clean = clean_problems(problems_frame)

    users_clean = clean_users(user_frame)

    submissions_clean = clean_submissions(submissions_frame)

    # Save cleaned datasets
    save_cleaned(
        problems_clean,
        users_clean,
        submissions_clean
    )


if __name__ == "__main__":
    main()