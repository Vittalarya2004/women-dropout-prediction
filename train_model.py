import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load Dataset
df = pd.read_csv("Women DropOut.csv")

# Clean Target Column
df["Dropped_Out"] = df["Dropped_Out"].map({
    "yes":1,
    "No":0,
    "NO":0
})

# Features and Target
X = df.drop("Dropped_Out", axis=1)
y = df["Dropped_Out"]

# Categorical Columns
cat_cols = X.select_dtypes(include=["object"]).columns

# Numerical Columns
num_cols = X.select_dtypes(exclude=["object"]).columns

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num",
         SimpleImputer(strategy="median"),
         num_cols),

        ("cat",
         Pipeline([
             ("imputer",
              SimpleImputer(strategy="most_frequent")),
             ("encoder",
              OneHotEncoder(handle_unknown="ignore"))
         ]),
         cat_cols)
    ]
)

# Model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42))
])

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Save Model
joblib.dump(model, "model.pkl")

print("Model Saved Successfully")