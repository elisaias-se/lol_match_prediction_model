# lol_match_prediction_model
This project is a machine learning model that predicts the outcome of League of Legends ranked matches **before they begin** using pre-game player and match history. The goal of the project is to evaluate the claim that Riot Games' matchmaking system gives every ranked match an approximately 50/50 chance of winning.

The model was trained on a public dataset containing ranked matches played throughout 2024. After training, it achieved an average of **71–73%** across accuracy, precision, recall, and F1 score. These results suggest that, based on the features available before a match starts, the outcome of many ranked games can be predicted significantly better than random chance. This indicates that the likelihood of winning is often influenced by measurable pre-game factors rather than being an even 50/50 for every match.

## How to Train a New Model

To train a new model using this program:

1. Replace `dataset/preprocess/processed_matches.csv` with your new preprocessed dataset.
   - The dataset must contain all of the same input features used during training and follow the same formatting as the processed_matches.csv

2. 

2. From the project's root directory, run:
```bash
pip install requirements.txt
```
then run

```bash
python src/main.py
