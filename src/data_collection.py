import requests
import json
import time
import random
from pathlib import Path
from datetime import datetime, timezone


# ==========================================
# CONFIGURATION
# ==========================================

BASE_URL = "https://codeforces.com/api"

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = BASE_DIR / "data" / "raw" / "raw_data.json"

MIN_GAP = 2.1
last_call = 0.0

BATCH_SIZE = 1000
RANDOM_SEED = 42

EXCLUDED_HANDLES = {"tourist"}


# ==========================================
# RATING CATEGORIES
# ==========================================

RATING_CATEGORIES = {
    "Newbie": (0, 1199),
    "Pupil": (1200, 1399),
    "Specialist": (1400, 1599),
    "Expert": (1600, 1899),
    "Candidate Master": (1900, 2099)
}


# ==========================================
# API REQUEST
# ==========================================

def fetch_api(endpoint, params=None):

    global last_call

    wait = MIN_GAP - (time.monotonic() - last_call)

    if wait > 0:
        time.sleep(wait)

    url = f"{BASE_URL}/{endpoint}"

    response = requests.get(
        url,
        params=params,
        timeout=60
    )

    last_call = time.monotonic()

    # Codeforces sends JSON even for errors, so read it first
    # to get the real error message.
    try:
        data = response.json()
    except ValueError:
        response.raise_for_status()
        raise Exception("Response was not valid JSON")

    if data.get("status") != "OK":
        raise Exception(
            data.get("comment", "API request failed")
        )

    return data


# ==========================================
# SELECT 25 USERS
# ==========================================

def select_users():

    print("\nFetching active Codeforces users...")

    data = fetch_api(
        "user.ratedList",
        {
            "activeOnly": "true",
            "includeRetired": "false"
        }
    )

    all_users = data["result"]

    print("Available users:", len(all_users))

    rng = random.Random(RANDOM_SEED)

    selected_users = {}
    selected_handles = []

    excluded = {h.lower() for h in EXCLUDED_HANDLES}

    for category, (low, high) in RATING_CATEGORIES.items():

        candidates = [
            user for user in all_users
            if low <= user.get("rating", -1) <= high
            and user.get("handle", "").lower() not in excluded
        ]

        if len(candidates) < 5:
            raise Exception(
                f"Not enough users in category {category}"
            )

        chosen = rng.sample(candidates, 5)

        selected_users[category] = chosen

        print(f"\n{category}:")

        for user in chosen:

            handle = user["handle"]

            selected_handles.append(handle)

            print(f"{handle} - Rating: {user['rating']}")

    print("\nTotal selected:", len(selected_handles))

    return selected_users, selected_handles


# ==========================================
# COLLECT ALL SUBMISSIONS
# ==========================================

def collect_submissions(handle):

    submissions = []

    start = 1

    while True:

        print(
            f"Fetching {handle}: starting at {start}"
        )

        data = fetch_api(
            "user.status",
            {
                "handle": handle,
                "from": start,
                "count": BATCH_SIZE
            }
        )

        batch = data["result"]

        submissions.extend(batch)

        if len(batch) < BATCH_SIZE:
            break

        start += BATCH_SIZE

    return submissions


# ==========================================
# LOAD EXISTING PROGRESS
# ==========================================

def load_existing():

    if not RAW_FILE.exists():
        return None

    try:
        with open(RAW_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except (ValueError, OSError):
        return None


# ==========================================
# SAVE JSON
# ==========================================

def save_data(raw_data):

    RAW_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(RAW_FILE, "w", encoding="utf-8") as file:

        json.dump(
            raw_data,
            file,
            ensure_ascii=False,
            separators=(",", ":")
        )


# ==========================================
# MAIN
# ==========================================

def main():

    print("\n====================================")
    print("       CF COACH DATA COLLECTOR")
    print("====================================")

    try:

        raw_data = load_existing()

        if raw_data and raw_data.get("collection_complete"):
            print("\nData is already collected.")
            print("Delete this file to collect again:", RAW_FILE)
            return

        # 1. Select users (or resume the same users from the saved file)

        if raw_data is None:

            selected_users, handles = select_users()

            raw_data = {
                "collected_at": datetime.now(
                    timezone.utc
                ).isoformat(),

                "handles": handles,

                "rating_categories": {},

                "problems": None,

                "users": None,

                "submissions": {},

                "collection_complete": False
            }

            for category, users in selected_users.items():

                raw_data["rating_categories"][category] = [
                    {
                        "handle": user["handle"],
                        "rating": user["rating"]
                    }
                    for user in users
                ]

            save_data(raw_data)

        else:
            print("\nResuming from saved progress...")

        handles = raw_data["handles"]

        # 2. Collect problemset

        if raw_data["problems"] is None:

            print("\nCollecting Codeforces problemset...")

            raw_data["problems"] = fetch_api("problemset.problems")

            save_data(raw_data)

        print(
            "Total problems:",
            len(raw_data["problems"]["result"]["problems"])
        )

        # 3. Collect user profiles

        if raw_data["users"] is None:

            print("\nCollecting user profiles...")

            raw_data["users"] = fetch_api(
                "user.info",
                {"handles": ";".join(handles)}
            )

            save_data(raw_data)

        print(
            "Profiles collected:",
            len(raw_data["users"]["result"])
        )

        # 4. Collect submissions (skip users already done)

        for index, handle in enumerate(handles, start=1):

            print("\n====================================")
            print(f"USER {index}/{len(handles)}: {handle}")
            print("====================================")

            if handle in raw_data["submissions"]:
                print("Already collected, skipping.")
                continue

            submissions = collect_submissions(handle)

            raw_data["submissions"][handle] = submissions

            print(f"Submissions collected: {len(submissions)}")

            # Save progress after every user
            save_data(raw_data)

        # 5. Mark collection complete

        raw_data["collection_complete"] = True

        save_data(raw_data)

        # 6. Final summary

        total_submissions = sum(
            len(items)
            for items in raw_data["submissions"].values()
        )

        print("\n====================================")
        print("       COLLECTION COMPLETED")
        print("====================================")

        print("Total users:", len(handles))
        print("Total submissions:", total_submissions)
        print("File:", RAW_FILE)

    except Exception as error:

        print("\nERROR:", error)

        print("Progress is saved. Run again to resume.")


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()