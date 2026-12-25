
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor

# 1. Load dataset
df = pd.read_csv("data/converted_file.csv")

# 2. Define input features and target
X = df.drop(columns=["Carbon_Emissions_kgCO2"])
y = df["Carbon_Emissions_kgCO2"]

# 3. Identify numerical and categorical columns
categorical_features = [
    "Food_Type",
    "Housing_Type",
    "Transportation_Mode",
    "Recycling_Habits"
]

numerical_features = [
    "Clothing_Spend_per_Month",
    "Energy_Usage_kWh_per_Month",
    "Water_Usage_Liters_per_Day",
    "Consumption_Spend_per_Month"
]

# 4. Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        ("numerical", "passthrough", numerical_features)
    ]
)

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 6. Define models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        objective="reg:squarederror",
        n_jobs=-1
    )
}

# 7. Train and evaluate models
results = {}
trained_pipelines = {}

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Cross-validation on training data
    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring="neg_mean_absolute_error",
        n_jobs=-1
    )

    # Train model
    pipeline.fit(X_train, y_train)

    # Predict test data
    predictions = pipeline.predict(X_test)

    # Evaluation
    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(
        y_test, predictions
    ) ** 0.5

    results[name] = {
        "R2": r2,
        "MAE": mae,
        "RMSE": rmse,
        "CV_MAE": -cv_scores.mean()
    }

    trained_pipelines[name] = pipeline

    print(f"\n{name}")
    print("R2:", round(r2, 4))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("Cross-validation MAE:", round(-cv_scores.mean(), 4))

# 8. Select model using cross-validation MAE
best_model_name = min(
    results,
    key=lambda name: results[name]["CV_MAE"]
)

best_model = trained_pipelines[best_model_name]

# 9. Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/carbon_emissions_model.pkl"
)

# 10. Display results
print("\n-----------------------------")
print("BEST MODEL:", best_model_name)
print("-----------------------------")

print("\nModel saved successfully!")
