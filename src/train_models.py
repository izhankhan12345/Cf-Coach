import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_DIR / "data" / "processed" / "user_problem_model.csv"
)

FEATURE_CONFIG_PATH = (
    PROJECT_DIR / "data" / "processed" / "feature_columns.json"
)

RANDOM_SEED = 42
TARGET_COLUMN = "solved"

ID_COLUMNS = [
    "handle",
    "problem_contestId",
    "problem_index",
    "problem_name"
]

EXPECTED_FEATURE_COUNT = 41


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset file was not found: {DATASET_PATH}"
        )

    dataset = pd.read_csv(DATASET_PATH)

    print("Dataset loaded successfully.")
    print("Dataset shape:", dataset.shape)

    return dataset


# ============================================================
# 3. LOAD FEATURE CONFIGURATION
# ============================================================

def load_feature_configuration():

    if not FEATURE_CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Feature configuration file was not found: "
            f"{FEATURE_CONFIG_PATH}"
        )

    with FEATURE_CONFIG_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        feature_configuration = json.load(file)

    if "classification_features" not in feature_configuration:
        raise ValueError(
            "feature_columns.json must contain "
            "'classification_features'."
        )

    feature_columns = feature_configuration[
        "classification_features"
    ]

    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError(
            "classification_features must be a non-empty list."
        )

    if len(feature_columns) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} classification "
            f"features, but found {len(feature_columns)}."
        )

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError(
            "Duplicate feature columns found."
        )

    print(
        "Loaded classification feature columns:",
        len(feature_columns)
    )

    return feature_columns


# ============================================================
# 4. VALIDATE DATASET
# ============================================================

def validate_dataset(dataset, feature_columns):

    required_columns = (
        ID_COLUMNS
        + [TARGET_COLUMN]
        + feature_columns
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in dataset.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}"
        )

    forbidden_features = set(
        ID_COLUMNS + [TARGET_COLUMN]
    )

    included_forbidden = [
        column
        for column in feature_columns
        if column in forbidden_features
    ]

    if included_forbidden:
        raise ValueError(
            "Identifier and target columns cannot be used as features: "
            f"{included_forbidden}"
        )

    if dataset[required_columns].isnull().any().any():
        raise ValueError(
            "Required dataset columns contain missing values."
        )

    non_numeric = [
        column
        for column in feature_columns
        if not pd.api.types.is_numeric_dtype(dataset[column])
    ]

    if non_numeric:
        raise ValueError(
            f"Non-numeric feature columns found: {non_numeric}"
        )

    target_values = set(dataset[TARGET_COLUMN].unique())

    if target_values != {0, 1}:
        raise ValueError(
            "The target column must contain both 0 and 1; "
            f"found {target_values}."
        )

    dataset[TARGET_COLUMN] = dataset[TARGET_COLUMN].astype(int)

    print("\nDataset validation passed.")

    print(
        "\nClass distribution "
        "(0 = no accepted submission observed, "
        "1 = accepted submission observed):"
    )

    print(
        dataset[TARGET_COLUMN]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(
        "\nThe classes are imbalanced, so accuracy alone "
        "is not sufficient to judge model performance."
    )


# ============================================================
# 5. PREPARE FEATURES AND TARGET
# ============================================================

def prepare_features_and_target(dataset, feature_columns):

    features = dataset[feature_columns].copy()

    target = dataset[TARGET_COLUMN].copy()

    return features, target


# ============================================================
# 6. TRAIN/TEST SPLIT BY USER
# ============================================================

def split_by_user(dataset, features, target):

    unique_handles = dataset["handle"].unique()

    training_handles, testing_handles = train_test_split(
        unique_handles,
        test_size=0.2,
        random_state=RANDOM_SEED
    )

    training_rows = dataset["handle"].isin(
        training_handles
    )

    testing_rows = dataset["handle"].isin(
        testing_handles
    )

    training_data = dataset.loc[training_rows]

    testing_data = dataset.loc[testing_rows]

    training_features = features.loc[training_rows]

    testing_features = features.loc[testing_rows]

    training_target = target.loc[training_rows]

    testing_target = target.loc[testing_rows]

    # Check that no user appears in both datasets.

    overlap = (
        set(training_handles)
        .intersection(set(testing_handles))
    )

    if overlap:
        raise ValueError(
            "A user appears in both training and testing datasets."
        )

    # Both classes must exist in both datasets.

    for split_name, split_target in (
        ("training", training_target),
        ("testing", testing_target)
    ):

        if set(split_target.unique()) != {0, 1}:
            raise ValueError(
                f"The {split_name} user split does not contain "
                "both classes (0 and 1). "
                "Adjust the user split. "
                "A row-based fallback will not be used."
            )

    print("\n" + "=" * 50)
    print("USER-BASED TRAIN/TEST SPLIT")
    print("=" * 50)

    print(
        "Number of training users:",
        len(training_handles)
    )

    print(
        "Number of testing users:",
        len(testing_handles)
    )

    print(
        "Training dataset shape:",
        training_data.shape
    )

    print(
        "Testing dataset shape:",
        testing_data.shape
    )

    print("\nTraining target distribution:")

    print(
        training_target.value_counts()
        .sort_index()
        .to_string()
    )

    print("\nTesting target distribution:")

    print(
        testing_target.value_counts()
        .sort_index()
        .to_string()
    )

    return (
        training_handles,
        testing_handles,
        training_data,
        testing_data,
        training_features,
        testing_features,
        training_target,
        testing_target
    )


# ============================================================
# 7. LOGISTIC REGRESSION
# ============================================================

def train_logistic_regression(
    training_features,
    testing_features,
    training_target
):

    print("\nTraining Logistic Regression...")

    # Scale training and testing features.

    scaler = StandardScaler()

    scaled_training_features = scaler.fit_transform(
        training_features
    )

    scaled_testing_features = scaler.transform(
        testing_features
    )

    # Create and train Logistic Regression.

    model = LogisticRegression(max_iter=1000)

    model.fit(
        scaled_training_features,
        training_target
    )

    # Make predictions.

    predictions = model.predict(
        scaled_testing_features
    )

    # Get probability of class 1.

    probabilities = model.predict_proba(
        scaled_testing_features
    )

    solved_column = list(model.classes_).index(1)

    solved_probabilities = probabilities[:, solved_column]

    return (
        model,
        scaler,
        predictions,
        solved_probabilities
    )


# ============================================================
# 8. RANDOM FOREST
# ============================================================

def train_random_forest(
    training_features,
    testing_features,
    training_target
):

    print("\nTraining Random Forest...")

    # Create Random Forest.

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_SEED
    )

    # Train using original features.

    model.fit(
        training_features,
        training_target
    )

    # Make predictions.

    predictions = model.predict(
        testing_features
    )

    # Get probability of class 1.

    probabilities = model.predict_proba(
        testing_features
    )

    solved_column = list(model.classes_).index(1)

    solved_probabilities = probabilities[:, solved_column]

    return (
        model,
        predictions,
        solved_probabilities
    )


# ============================================================
# 9. MODEL EVALUATION
# ============================================================

def calculate_manual_metrics(
    actual_values,
    predicted_values
):

    labels = [0, 1]

    results = {}

    # Calculate metrics separately for each class.

    for label in labels:

        true_positive = 0
        true_negative = 0
        false_positive = 0
        false_negative = 0

        for actual, predicted in zip(
            actual_values,
            predicted_values
        ):

            actual_is_label = actual == label

            predicted_is_label = predicted == label

            if actual_is_label and predicted_is_label:

                true_positive += 1

            elif not actual_is_label and not predicted_is_label:

                true_negative += 1

            elif not actual_is_label and predicted_is_label:

                false_positive += 1

            else:

                false_negative += 1

        # Calculate precision.

        if true_positive + false_positive == 0:
            precision = 0.0

        else:
            precision = (
                true_positive
                / (true_positive + false_positive)
            )

        # Calculate recall.

        if true_positive + false_negative == 0:
            recall = 0.0

        else:
            recall = (
                true_positive
                / (true_positive + false_negative)
            )

        # Calculate F1-score.

        if precision + recall == 0:
            f1 = 0.0

        else:
            f1 = (
                2 * precision * recall
                / (precision + recall)
            )

        results[label] = {
            "TP": true_positive,
            "TN": true_negative,
            "FP": false_positive,
            "FN": false_negative,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        }

    # Calculate accuracy manually.

    correct = 0

    for actual, predicted in zip(
        actual_values,
        predicted_values
    ):

        if actual == predicted:
            correct += 1

    results["accuracy"] = correct / len(actual_values)

    return results


def evaluate_model(
    model_name,
    actual_values,
    predicted_values
):

    labels = [0, 1]

    # Manual evaluation.

    manual = calculate_manual_metrics(
        actual_values,
        predicted_values
    )

    # Scikit-learn evaluation.

    sklearn_accuracy = accuracy_score(
        actual_values,
        predicted_values
    )

    sklearn_precision = precision_score(
        actual_values,
        predicted_values,
        labels=labels,
        average=None,
        zero_division=0
    )

    sklearn_recall = recall_score(
        actual_values,
        predicted_values,
        labels=labels,
        average=None,
        zero_division=0
    )

    sklearn_f1 = f1_score(
        actual_values,
        predicted_values,
        labels=labels,
        average=None,
        zero_division=0
    )

    matrix = confusion_matrix(
        actual_values,
        predicted_values,
        labels=labels
    )

    report = classification_report(
        actual_values,
        predicted_values,
        labels=labels,
        target_names=[
            "No accepted submission (0)",
            "Accepted submission (1)"
        ],
        zero_division=0
    )

    # Display results.

    print("\n" + "=" * 50)
    print(model_name, "EVALUATION")
    print("=" * 50)

    print(
        "\nConfusion Matrix "
        "(rows = actual [0, 1], columns = predicted [0, 1]):"
    )

    print(matrix)

    for position, label in enumerate(labels):

        class_metrics = manual[label]

        print(f"\nClass {label}:")

        print(
            f"TP = {class_metrics['TP']}, "
            f"TN = {class_metrics['TN']}, "
            f"FP = {class_metrics['FP']}, "
            f"FN = {class_metrics['FN']}"
        )

        print(
            f"Manual Precision = "
            f"{class_metrics['precision']:.4f}"
        )

        print(
            f"Manual Recall = "
            f"{class_metrics['recall']:.4f}"
        )

        print(
            f"Manual F1-score = "
            f"{class_metrics['f1_score']:.4f}"
        )

        print(
            f"Sklearn Precision = "
            f"{sklearn_precision[position]:.4f}"
        )

        print(
            f"Sklearn Recall = "
            f"{sklearn_recall[position]:.4f}"
        )

        print(
            f"Sklearn F1-score = "
            f"{sklearn_f1[position]:.4f}"
        )

    print(
        f"\nManual Accuracy = {manual['accuracy']:.4f}"
    )

    print(
        f"Sklearn Accuracy = {sklearn_accuracy:.4f}"
    )

    print("\nClassification Report:")
    print(report)

    # Verify manual calculations against scikit-learn.

    if not np.isclose(
        manual["accuracy"],
        sklearn_accuracy
    ):

        raise ValueError(
            f"Manual accuracy does not match sklearn "
            f"for {model_name}."
        )

    for position, label in enumerate(labels):

        if not np.isclose(
            manual[label]["precision"],
            sklearn_precision[position]
        ):

            raise ValueError(
                f"Manual precision does not match sklearn "
                f"for class {label}."
            )

        if not np.isclose(
            manual[label]["recall"],
            sklearn_recall[position]
        ):

            raise ValueError(
                f"Manual recall does not match sklearn "
                f"for class {label}."
            )

        if not np.isclose(
            manual[label]["f1_score"],
            sklearn_f1[position]
        ):

            raise ValueError(
                f"Manual F1-score does not match sklearn "
                f"for class {label}."
            )

    print(
        "\nManual calculations successfully verified "
        "against scikit-learn."
    )

    return {
        "manual": manual,
        "sklearn_accuracy": sklearn_accuracy,
        "sklearn_precision": sklearn_precision,
        "sklearn_recall": sklearn_recall,
        "sklearn_f1": sklearn_f1,
        "confusion_matrix": matrix,
        "classification_report": report
    }


# ============================================================
# 10. MODEL COMPARISON
# ============================================================

def print_model_comparison(
    logistic_results,
    forest_results
):

    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)

    print(
        "Model                    Class  Accuracy  "
        "Precision  Recall  F1-score"
    )

    for model_name, results in (
        ("Logistic Regression", logistic_results),
        ("Random Forest", forest_results)
    ):

        for position, label in enumerate([0, 1]):

            print(
                f"{model_name:<24} "
                f"{label:<6} "
                f"{results['sklearn_accuracy']:.4f}    "
                f"{results['sklearn_precision'][position]:.4f}     "
                f"{results['sklearn_recall'][position]:.4f}  "
                f"{results['sklearn_f1'][position]:.4f}"
            )


# ============================================================
# 11. SAVE MODELS AND REPORTS
# ============================================================

def save_outputs(
    feature_columns,
    training_handles,
    testing_handles,
    testing_data,
    testing_target,
    logistic_model,
    logistic_scaler,
    forest_model,
    logistic_predictions,
    logistic_probabilities,
    forest_predictions,
    forest_probabilities,
    logistic_results,
    forest_results
):

    models_directory = PROJECT_DIR / "models"

    reports_directory = PROJECT_DIR / "reports"

    models_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    reports_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save models.

    model_filenames = {
        "logistic_regression": "models/logistic_regression.pkl",
        "logistic_scaler": "models/logistic_scaler.pkl",
        "random_forest": "models/random_forest.pkl"
    }

    model_objects = {
        "logistic_regression": logistic_model,
        "logistic_scaler": logistic_scaler,
        "random_forest": forest_model
    }

    for model_key, model_object in model_objects.items():

        model_path = (
            PROJECT_DIR / model_filenames[model_key]
        )

        with model_path.open("wb") as file:

            pickle.dump(
                model_object,
                file
            )

    # Save classification metrics.

    metrics_rows = []

    for model_name, results in (
        ("Logistic Regression", logistic_results),
        ("Random Forest", forest_results)
    ):

        for position, label in enumerate([0, 1]):

            class_metrics = results["manual"][label]

            metrics_rows.append({
                "model": model_name,
                "class": label,
                "manual_accuracy": results["manual"]["accuracy"],
                "sklearn_accuracy": results["sklearn_accuracy"],
                "TP": class_metrics["TP"],
                "TN": class_metrics["TN"],
                "FP": class_metrics["FP"],
                "FN": class_metrics["FN"],
                "manual_precision": class_metrics["precision"],
                "sklearn_precision": results["sklearn_precision"][position],
                "manual_recall": class_metrics["recall"],
                "sklearn_recall": results["sklearn_recall"][position],
                "manual_f1_score": class_metrics["f1_score"],
                "sklearn_f1_score": results["sklearn_f1"][position]
            })

    pd.DataFrame(metrics_rows).to_csv(
        reports_directory / "classification_metrics.csv",
        index=False
    )

    # Save confusion matrices.

    for model_key, results in (
        ("logistic_regression", logistic_results),
        ("random_forest", forest_results)
    ):

        matrix_frame = pd.DataFrame(
            results["confusion_matrix"],
            index=["actual_0", "actual_1"],
            columns=["predicted_0", "predicted_1"]
        )

        matrix_frame.to_csv(
            reports_directory
            / f"confusion_matrix_{model_key}.csv",
            index=True,
            index_label="actual_class"
        )

    # Save classification report.

    with (
        reports_directory / "classification_report.txt"
    ).open("w", encoding="utf-8") as file:

        for model_name, results in (
            ("Logistic Regression", logistic_results),
            ("Random Forest", forest_results)
        ):

            file.write(f"{model_name}\n")

            file.write(
                "=" * len(model_name) + "\n"
            )

            file.write(
                results["classification_report"]
            )

            file.write(
                "\nManual one-vs-rest counts and metrics:\n"
            )

            for label in [0, 1]:

                file.write(
                    f"Class {label}: "
                    f"{results['manual'][label]}\n"
                )

            file.write(
                f"Manual accuracy: "
                f"{results['manual']['accuracy']:.6f}\n\n"
            )

    # Save test predictions.

    predictions_frame = pd.DataFrame({
        "handle": testing_data["handle"].to_numpy(),
        "problem_contestId": testing_data[
            "problem_contestId"
        ].to_numpy(),
        "problem_index": testing_data[
            "problem_index"
        ].to_numpy(),
        "problem_name": testing_data[
            "problem_name"
        ].to_numpy(),
        "actual_solved": testing_target.to_numpy(),
        "lr_predicted": logistic_predictions,
        "lr_probability_solved": logistic_probabilities,
        "rf_predicted": forest_predictions,
        "rf_probability_solved": forest_probabilities
    })

    predictions_frame.to_csv(
        reports_directory / "test_predictions.csv",
        index=False
    )

    # Save model metadata.

    metadata = {
        "feature_columns": feature_columns,
        "target_column": TARGET_COLUMN,
        "random_seed": RANDOM_SEED,
        "training_user_count": len(training_handles),
        "testing_user_count": len(testing_handles),
        "saved_model_filenames": model_filenames
    }

    with (
        reports_directory / "classification_metadata.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            metadata,
            file,
            indent=2
        )

    # Display saved files.

    print("\n" + "=" * 50)
    print("SAVED MODEL FILES")
    print("=" * 50)

    for model_filename in model_filenames.values():

        print(model_filename)

    print("\nSAVED REPORT FILES")

    for report_filename in [
        "classification_metrics.csv",
        "classification_report.txt",
        "confusion_matrix_logistic_regression.csv",
        "confusion_matrix_random_forest.csv",
        "test_predictions.csv",
        "classification_metadata.json"
    ]:

        print(f"reports/{report_filename}")


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 55)
    print("CF COACH - CLASSIFICATION MODEL TRAINING")
    print("=" * 55)

    dataset = load_dataset()

    feature_columns = load_feature_configuration()

    validate_dataset(
        dataset,
        feature_columns
    )

    features, target = prepare_features_and_target(
        dataset,
        feature_columns
    )

    # Split data by users.

    (
        training_handles,
        testing_handles,
        training_data,
        testing_data,
        training_features,
        testing_features,
        training_target,
        testing_target
    ) = split_by_user(
        dataset,
        features,
        target
    )

    # Train Logistic Regression.

    (
        logistic_model,
        logistic_scaler,
        logistic_predictions,
        logistic_probabilities
    ) = train_logistic_regression(
        training_features,
        testing_features,
        training_target
    )

    # Train Random Forest.

    (
        forest_model,
        forest_predictions,
        forest_probabilities
    ) = train_random_forest(
        training_features,
        testing_features,
        training_target
    )

    # Evaluate Logistic Regression.

    logistic_results = evaluate_model(
        "Logistic Regression",
        testing_target,
        logistic_predictions
    )

    # Evaluate Random Forest.

    forest_results = evaluate_model(
        "Random Forest",
        testing_target,
        forest_predictions
    )

    # Compare both models.

    print_model_comparison(
        logistic_results,
        forest_results
    )

    # Save trained models and reports.

    save_outputs(
        feature_columns,
        training_handles,
        testing_handles,
        testing_data,
        testing_target,
        logistic_model,
        logistic_scaler,
        forest_model,
        logistic_predictions,
        logistic_probabilities,
        forest_predictions,
        forest_probabilities,
        logistic_results,
        forest_results
    )

    print("\n" + "=" * 55)
    print("CLASSIFICATION TRAINING COMPLETED")
    print("=" * 55)


if __name__ == "__main__":

    main()