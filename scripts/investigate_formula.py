
import pandas as pd
import joblib

# Load dataset and trained pipeline
df = pd.read_csv("data/converted_file.csv")
model = joblib.load("models/carbon_emissions_model.pkl")

# Input features only
X = df.drop(columns=["Carbon_Emissions_kgCO2"])

# Categorical columns
categorical_columns = [
    "Food_Type",
    "Housing_Type",
    "Transportation_Mode",
    "Recycling_Habits"
]

# Use the first dataset row as our reference
baseline = X.iloc[[0]].copy()

baseline_prediction = model.predict(baseline)[0]

print("\nBASELINE INPUT")
print(baseline.to_string(index=False))
print(f"\nBaseline prediction: {baseline_prediction:.6f} kg CO2")

# Investigate each categorical feature separately
for column in categorical_columns:

    reference_value = baseline.iloc[0][column]

    print(f"\n{'=' * 55}")
    print(f"Feature: {column}")
    print(f"Reference category: {reference_value}")
    print(f"{'=' * 55}")

    for category in sorted(X[column].unique()):

        test_input = baseline.copy()
        test_input[column] = category

        prediction = model.predict(test_input)[0]
        difference = prediction - baseline_prediction

        print(
            f"{category:20s} | "
            f"Prediction: {prediction:10.4f} | "
            f"Difference: {difference:+10.4f}"
        )
