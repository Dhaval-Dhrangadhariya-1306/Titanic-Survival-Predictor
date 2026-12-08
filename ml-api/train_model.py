
# ============================================================
# STEP 1: IMPORT LIBRARIES
# ============================================================

import os
import joblib
import pandas as pd
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# ============================================================
# STEP 2: LOAD TITANIC DATASET
# ============================================================

df = sns.load_dataset("titanic")

selected_columns = [
    "survived",
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked"
]

df = df[selected_columns].copy()

print("Dataset loaded successfully!")
print(df.head())


# ============================================================
# STEP 3: SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop("survived", axis=1)

y = df["survived"]

numeric_features = [
    "age",
    "sibsp",
    "parch",
    "fare"
]

categorical_features = [
    "pclass",
    "sex",
    "embarked"
]


# ============================================================
# STEP 4: SPLIT DATA
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ============================================================
# STEP 5: CREATE PREPROCESSING PIPELINE
# ============================================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# ============================================================
# STEP 6: CREATE RANDOM FOREST MODEL
# ============================================================

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=3,
        random_state=42
    ))
])


# ============================================================
# STEP 7: TRAIN MODEL
# ============================================================

model.fit(X_train, y_train)

print("\nModel trained successfully!")


# ============================================================
# STEP 8: EVALUATE MODEL
# ============================================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Did Not Survive", "Survived"]
    )
)


# ============================================================
# STEP 9: SAVE COMPLETE PIPELINE USING JOBLIB
# ============================================================

os.makedirs("models", exist_ok=True)

model_path = os.path.join(
    "models",
    "titanic_model.joblib"
)

joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("Saved location:", model_path)


# ============================================================
# STEP 10: TEST SAVED MODEL
# ============================================================

loaded_model = joblib.load(model_path)

sample_passenger = pd.DataFrame({
    "pclass": [3],
    "sex": ["male"],
    "age": [25],
    "sibsp": [0],
    "parch": [0],
    "fare": [7.25],
    "embarked": ["S"]
})

prediction = loaded_model.predict(sample_passenger)

print("\nSaved Model Test:")

if prediction[0] == 1:
    print("Passenger may have survived.")
else:
    print("Passenger may not have survived.")
