# Iris Flower Classification - CodeAlpha Data Science Task 1

from pathlib import Path                      # to build folder paths

import matplotlib.pyplot as plt               # for graphs
import pandas as pd                           # for tables
from sklearn.datasets import load_iris        # built-in Iris dataset
from sklearn.linear_model import LogisticRegression   # our ML model
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split  # splits the data
from sklearn.preprocessing import StandardScaler      # scales the numbers

# Graphs are saved in an "outputs" folder next to this file
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ---------- STEP 1: Load the dataset ----------
iris = load_iris()                            # load the data
df = pd.DataFrame(iris.data, columns=iris.feature_names)   # 4 measurements
df["species"] = iris.target_names[iris.target]             # 0,1,2 -> names

# ---------- STEP 2: Explore the data ----------
print("First 5 rows:\n", df.head())
print("\nShape (rows, columns):", df.shape)
print("\nData types:\n", df.dtypes)
print("\nSummary statistics:\n", df.describe().round(2))
print("\nFlowers per species:\n", df["species"].value_counts())

# ---------- STEP 3: Check and preprocess ----------
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
# We keep the duplicate: two real flowers can have the same measurements

X = df[iris.feature_names]                    # inputs (features)
y = df["species"]                             # output (answer)

# ---------- STEP 4: Split into training and testing data ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,        # 20% for testing, 80% for training
    random_state=42,      # same split every time you run
    stratify=y)           # equal share of each species in both parts
print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Scaling: bring all measurements to a similar range
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # learn from train, then scale
X_test_scaled = scaler.transform(X_test)         # only scale the test data

# ---------- STEP 5: Build and train the model ----------
model = LogisticRegression()
model.fit(X_train_scaled, y_train)               # the model learns here

# ---------- STEP 6: Predict ----------
y_pred = model.predict(X_test_scaled)
results = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})
print("\nSample predictions:\n", results.head(10))

# Predict one new flower (values in cm)
new_flower = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=iris.feature_names)
new_prediction = model.predict(scaler.transform(new_flower))
print("\nNew flower is predicted as:", new_prediction[0])

# ---------- STEP 7: Evaluate ----------
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy * 100:.2f}%")
print("\nClassification report:\n", classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
print("Confusion matrix:\n", cm)

# ---------- STEP 8: Graphs ----------
# Graph 1: number of flowers per species
plt.figure()
df["species"].value_counts().plot(kind="bar")
plt.title("Flowers per Species")
plt.xlabel("Species")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "species_count.png")

# Graphs 2 and 3: sepal and petal scatter plots
for part in ["sepal", "petal"]:
    plt.figure()
    for name in iris.target_names:               # one color per species
        data = df[df["species"] == name]
        plt.scatter(data[f"{part} length (cm)"],
                    data[f"{part} width (cm)"], label=name)
    plt.title(f"{part.title()} Length vs Width")
    plt.xlabel("Length (cm)")
    plt.ylabel("Width (cm)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{part}_scatter.png")

# Graph 4: histograms of all four measurements
df[iris.feature_names].hist(figsize=(8, 6))
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "histograms.png")

# Graph 5: confusion matrix
ConfusionMatrixDisplay(cm, display_labels=model.classes_).plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png")

print("\nGraphs saved in:", OUTPUT_DIR)
plt.show()                                       # display all graphs
