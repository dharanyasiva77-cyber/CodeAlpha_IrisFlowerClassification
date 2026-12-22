# Iris Flower Classification (CodeAlpha Task 1)

Predicts the species of an Iris flower (setosa, versicolor, virginica) from four
measurements, using Logistic Regression.

## Run
    pip install -r requirements.txt
    python iris_classification.py

## Workflow
Load data -> explore -> check -> split (80/20) -> scale -> train -> predict ->
evaluate -> visualize.

## Result
Test accuracy: 93.33% (28 of 30 flowers, random_state=42).
Graphs are saved in the `outputs` folder.
