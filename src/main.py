from datetime import datetime
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Gets the project root regardless of where the script is run from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "preprocess"
    / "processed_matches.csv"
)

MODELS_DIRECTORY = PROJECT_ROOT / "models"
RESULTS_DIRECTORY = PROJECT_ROOT / "results"


def create_run_paths() -> dict:
    """
    Create unique model and result paths for the current training run.
    """

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"run_{timestamp}"

    model_path = (
        MODELS_DIRECTORY
        / f"gradient_boosting_{run_id}.joblib"
    )

    run_results_directory = RESULTS_DIRECTORY / run_id

    # Create folders automatically if they do not already exist.
    MODELS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    run_results_directory.mkdir(parents=True, exist_ok=True)

    return {
        "run_id": run_id,
        "model_path": model_path,
        "results_directory": run_results_directory,
    }


def load_data() -> pd.DataFrame:
    """Load the preprocessed match dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find the dataset at:\n{DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print(f"Loaded {len(df)} matches.")
    print(f"Dataset contains {len(df.columns)} columns.")

    return df


def prepare_features(df: pd.DataFrame):
    """Separate the input features from the prediction target."""

    required_columns = {"game_id", "team1_win"}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    # Save the game IDs so predictions can be later compared
    # to their original matches.
    game_ids = df["game_id"].copy()

    # game_id identifies the match but should not be used
    # as a prediction feature (noise to the prediction)
    X = df.drop(columns=["game_id", "team1_win"])
    y = df["team1_win"].astype(int)

    return X, y, game_ids


def build_model_pipeline(X: pd.DataFrame) -> Pipeline:
    """Create the preprocessing and Gradient Boosting pipeline."""

    numeric_columns = (
        X.select_dtypes(include=["number"])
        .columns
        .tolist()
    )

    categorical_columns = (
        X.select_dtypes(
            include=["object", "category", "string"]
        )
        .columns
        .tolist()
    )

    print(f"Numeric features: {len(numeric_columns)}")
    print(f"Categorical features: {len(categorical_columns)}")

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_columns,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            ),
        ]
    )

    classifier = GradientBoostingClassifier(
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def run_cross_validation(
    model,
    X_train,
    y_train,
    results_directory: Path,
) -> dict:
    """Run five-fold cross-validation on the training data."""

    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cross_validation,
        scoring="accuracy",
        n_jobs=-1,
    )

    mean_accuracy = scores.mean()
    standard_deviation = scores.std()

    print("\nFive-Fold Cross-Validation")
    print("-" * 30)
    print(f"Scores: {scores}")
    print(f"Mean accuracy: {mean_accuracy:.4f}")
    print(f"Standard deviation: {standard_deviation:.4f}")

    cross_validation_df = pd.DataFrame(
        {
            "fold": range(1, len(scores) + 1),
            "accuracy": scores,
        }
    )

    cross_validation_path = (
        results_directory
        / "cross_validation_scores.csv"
    )

    cross_validation_df.to_csv(
        cross_validation_path,
        index=False,
    )

    return {
        "scores": scores.tolist(),
        "mean_accuracy": float(mean_accuracy),
        "standard_deviation": float(standard_deviation),
    }


def evaluate_model(
    model,
    X_test,
    y_test,
    test_game_ids,
    results_directory: Path,
) -> dict:
    """Evaluate the trained model and save the results."""

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    matrix = confusion_matrix(y_test, predictions)

    print("\nTest Results")
    print("-" * 30)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 score:  {f1:.4f}")

    print("\nPrediction Summary (Confusion Matrix)")
    print()

    print("+------------------------+----------------------+----------------------+")
    print("| Actual Match Result    | Predicted Team 1 Win | Predicted Team 2 Win |")
    print("+------------------------+----------------------+----------------------+")
    print(f"| Team 1 Won             | {matrix[1][1]:^20} | {matrix[1][0]:^20} |")
    print(f"| Team 2 Won             | {matrix[0][1]:^20} | {matrix[0][0]:^20} |")
    print("+------------------------+----------------------+----------------------+")

    # Save the confusion matrix as a CSV.
    confusion_matrix_df = pd.DataFrame(
        [
            [matrix[1][1], matrix[1][0]],
            [matrix[0][1], matrix[0][0]],
        ],
        index=[
            "Team 1 Won",
            "Team 2 Won",
        ],
        columns=[
            "Predicted Team 1 Win",
            "Predicted Team 2 Win",
        ],
    )

    confusion_matrix_path = (
        results_directory
        / "confusion_matrix.csv"
    )

    confusion_matrix_df.to_csv(
        confusion_matrix_path,
        index_label="Actual Match Result",
    )

    predictions_df = pd.DataFrame(
        {
            "game_id": test_game_ids.to_numpy(),
            "actual_team1_win": y_test.to_numpy(),
            "predicted_team1_win": predictions,
            "team1_win_probability": probabilities,
        }
    )

    predictions_path = (
        results_directory
        / "test_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": matrix.tolist(),
    }


def save_feature_importance(
    model: Pipeline,
    results_directory: Path,
) -> None:
    """
    Save the importance assigned to every processed feature.
    """

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    importance_values = classifier.feature_importances_

    feature_importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance_values,
        }
    )

    feature_importance_df = feature_importance_df.sort_values(
        by="importance",
        ascending=False,
    )

    feature_importance_path = (
        results_directory
        / "feature_importance.csv"
    )

    feature_importance_df.to_csv(
        feature_importance_path,
        index=False,
    )

    print(
        "\nFeature Significance"
    )
    print("-" * 60)
    print(feature_importance_df.head(10).to_string(index=False))


def save_metrics(
    run_id: str,
    evaluation_results: dict,
    cross_validation_results: dict,
    training_size: int,
    testing_size: int,
    total_features: int,
    results_directory: Path,
) -> None:
    """Save the run settings and evaluation metrics as JSON."""

    metrics = {
        "run_id": run_id,
        "model": "GradientBoostingClassifier",
        "dataset": str(DATA_PATH),
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "random_state": 42,
        "test_size": 0.20,
        "training_matches": training_size,
        "testing_matches": testing_size,
        "input_feature_count": total_features,
        "cross_validation": cross_validation_results,
        "test_results": evaluation_results,
    }

    metrics_path = (
        results_directory
        / "evaluation_metrics.json"
    )

    with metrics_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
        )


def main() -> None:
    run_paths = create_run_paths()

    run_id = run_paths["run_id"]
    model_path = run_paths["model_path"]
    results_directory = run_paths["results_directory"]

    print(f"Starting training run: {run_id}")

    df = load_data()

    X, y, game_ids = prepare_features(df)

    print("\nTarget distribution:")
    print(y.value_counts())

    (
        X_train,
        X_test,
        y_train,
        y_test,
        game_ids_train,
        game_ids_test,
    ) = train_test_split(
        X,
        y,
        game_ids,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print(f"\nTraining matches: {len(X_train)}")
    print(f"Testing matches: {len(X_test)}")

    model = build_model_pipeline(X)

    cross_validation_results = run_cross_validation(
        model,
        X_train,
        y_train,
        results_directory,
    )

    print("\nTraining final model...")
    model.fit(X_train, y_train)

    evaluation_results = evaluate_model(
        model,
        X_test,
        y_test,
        game_ids_test,
        results_directory,
    )

    save_feature_importance(
        model,
        results_directory,
    )

    save_metrics(
        run_id=run_id,
        evaluation_results=evaluation_results,
        cross_validation_results=cross_validation_results,
        training_size=len(X_train),
        testing_size=len(X_test),
        total_features=X.shape[1],
        results_directory=results_directory,
    )

    joblib.dump(model, model_path)

    print("\nTraining run complete.")
    print(f"Saved trained model to:\n{model_path}")
    print(f"\nSaved run results to:\n{results_directory}")


if __name__ == "__main__":
    main()