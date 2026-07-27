from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

#Change this with data you want to test the model on, must match same parameters as preprocessed data
#for the sake of simiplicity and the smaller scope of the project, we will test this model on 'seen' data
DATA_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "preprocess"
    / "processed_matches.csv"
)

# Replace this with the exact saved model filename
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "gradient_boosting_run_20260726_153733.joblib"
)

RESULTS_PATH = (
    PROJECT_ROOT
    / "results/model_testing"
    / "reused_model_predictions.csv"
)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{DATA_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    # Load the processed match data
    df = pd.read_csv(DATA_PATH)

    required_columns = {"game_id", "team1_win"}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    # Preserve IDs and known results for comparison
    game_ids = df["game_id"].copy()
    y_actual = df["team1_win"].astype(int)

    # Match the same feature preparation used during training
    X = df.drop(columns=["game_id", "team1_win"])

    # Load the saved preprocessing + classifier pipeline
    model = joblib.load(MODEL_PATH)

    # Make predictions without retraining
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    accuracy = accuracy_score(y_actual, predictions)
    precision = precision_score(
        y_actual,
        predictions,
        zero_division=0,
    )
    recall = recall_score(
        y_actual,
        predictions,
        zero_division=0,
    )
    f1 = f1_score(
        y_actual,
        predictions,
        zero_division=0,
    )

    matrix = confusion_matrix(y_actual, predictions)

    print("\nLoaded Model Evaluation")
    print("-" * 30)
    print(f"Matches evaluated: {len(df)}")
    print(f"Accuracy:  {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1 score:  {f1:.2%}")

    print("\nConfusion Matrix")
    print(matrix)

    results = pd.DataFrame(
        {
            "game_id": game_ids,
            "actual_team1_win": y_actual,
            "predicted_team1_win": predictions,
            "predicted_winner": [
                "Team 1" if value == 1 else "Team 2"
                for value in predictions
            ],
            "actual_winner": [
                "Team 1" if value == 1 else "Team 2"
                for value in y_actual
            ],
            "team2_win_probability": probabilities[:, 0],
            "team1_win_probability": probabilities[:, 1],
            "correct_prediction": predictions == y_actual,
        }
    )

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        RESULTS_PATH,
        index=False,
    )

    print(f"\nPredictions saved to:\n{RESULTS_PATH}")

    print("\nFirst 10 Predictions")
    print(
        results[
            [
                "game_id",
                "actual_winner",
                "predicted_winner",
                "team1_win_probability",
                "correct_prediction",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()