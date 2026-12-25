
import pandas as pd
import numpy as np

# Load original dataset
df = pd.read_csv("data/converted_file.csv")

# Categorical contribution mappings
food_effect = {
    "Non-Vegetarian": 0,
    "Mixed": -10,
    "Vegan": -25,
    "Vegetarian": -20
}

housing_effect = {
    "Apartment": 0,
    "Dormitory": -15,
    "Own_House": 15,
    "Shared_House": -7.5
}

transport_effect = {
    "Public_Transport": 0,
    "Bicycle": -20,
    "Car": 80,
    "Walking": -20
}

recycling_effect = {
    "Always": 0,
    "Sometimes": 5,
    "Never": 12.5
}

# Calculate emissions using our suspected formula
predicted = (
    82.5
    + 0.01 * df["Clothing_Spend_per_Month"]
    + 0.50 * df["Energy_Usage_kWh_per_Month"]
    + 0.05 * df["Water_Usage_Liters_per_Day"]
    + 0.005 * df["Consumption_Spend_per_Month"]
    + df["Food_Type"].map(food_effect)
    + df["Housing_Type"].map(housing_effect)
    + df["Transportation_Mode"].map(transport_effect)
    + df["Recycling_Habits"].map(recycling_effect)
)

# Compare formula output with actual target
actual = df["Carbon_Emissions_kgCO2"]

errors = np.abs(actual - predicted)

print("FORMULA VERIFICATION RESULTS")
print("-" * 40)
print("Maximum difference:", errors.max())
print("Mean difference:", errors.mean())
print("Matching records:", np.isclose(actual, predicted, atol=1e-8).sum())
print("Total records:", len(df))
print("Formula matches all records:", np.allclose(actual, predicted, atol=1e-8))
