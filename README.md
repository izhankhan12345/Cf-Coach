# CF Coach
### Predicting Problem Solvability and Recommending Practice Problems Using Codeforces Data

## Project Overview

CF Coach is a machine learning-based recommendation system that analyzes Codeforces user submission history and recommends programming problems.

The system uses user performance, problem ratings, and problem tags to estimate the probability of solving a problem and recommend suitable practice problems.

It also identifies a user's three weakest programming topics based on their previous attempts.

## Features

- Collects user profiles, problem information, and submissions using the Codeforces API.
- Cleans and prepares collected data using Pandas.
- Trains Logistic Regression and Random Forest classification models.
- Uses K-Means clustering to group problems.
- Identifies the user's three weakest topics.
- Predicts the probability of solving unattempted problems.
- Recommends five suitable problems.
- Displays problem ratings, tags, predicted probabilities, clusters, and Codeforces links.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Requests
- JSON

## Project Structure

```text
CF-Coach/
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│
├── models/
├── reports/
│
├── src/
│   ├── main.py
│   ├── data_collection.py
│   ├── data_cleaning.py
│   ├── prepare_dataset.py
│   ├── train_models.py
│   ├── clustering.py
│   └── recommender.py
│
├── README.md
└── requirements.txt
```

## Installation

Clone the repository:

```bash
git clone https://github.com/izankhan12345/CF-Coach.git
```

Move into the project directory:

```bash
cd CF-Coach
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the application using:

```bash
python src/main.py
```

Enter a Codeforces handle from the available dataset when prompted.

The system will display the user's weakest topics and recommend five programming problems with their predicted solve probabilities and direct Codeforces links.

## Machine Learning Models

**Logistic Regression:** Used for classification and estimating problem-solving probability.

**Random Forest:** Used for classification and predicting whether a user is likely to solve a problem.

**K-Means:** Used to group programming problems into clusters based on their ratings and tags.

## Dataset

The project uses publicly available data collected through the Codeforces API.

The dataset includes:
- User profiles
- Programming problems
- User submission histories

The classification dataset is prepared from user-problem attempts. An accepted submission is labelled as solved, while an attempted problem without an observed accepted submission is labelled as not solved.

## Current Project Scope

The current recommendation system works with the collected local dataset of 25 Codeforces users. Users select a handle from the available dataset.

The system uses previously trained models to generate recommendations. It does not fetch fresh user submission history during each recommendation run.

## Future Improvements

- Integrate live Codeforces API access for new users.
- Automatically update user submission history.
- Improve recommendations using newly collected data.
- Expand the dataset to include more users.

## Author

Izhan Khan AI Student  
FAST National University of Computer and Emerging Sciences  
Karachi, Pakistan