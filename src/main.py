import subprocess
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
RECOMMENDER_PATH = BASE_DIR / "src" / "recommender.py"


def main():

    print("\n================================")
    print("       CF COACH")
    print("================================")

    print("\nStarting recommendation system...\n")

    subprocess.run(
        [sys.executable, str(RECOMMENDER_PATH)],
        cwd=BASE_DIR,
        check=True
    )


if __name__ == "__main__":
    main()