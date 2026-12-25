
# GreenAudit – Dataset Analysis and Formula Investigation

## 1. Dataset Overview

**Dataset Name:** Campus Sustainability and Carbon Emissions Data

**Source:** Kaggle  
**Creator:** zara2099  
**Dataset Link:** https://www.kaggle.com/datasets/zara2099/campus-sustainability-and-carbon-emissions-data

**Dataset Size:**
- Total Records: 1,000
- Total Columns: 9
- Input Features: 8
- Target Variable: 1

Each row represents a student's typical behaviour and its associated carbon emissions.

## 2. Dataset Features

| Feature | Description |
|---|---|
| Clothing_Spend_per_Month | Monthly clothing expenditure |
| Food_Type | Student's dietary preference |
| Housing_Type | Type of accommodation |
| Energy_Usage_kWh_per_Month | Monthly electricity consumption |
| Water_Usage_Liters_per_Day | Daily water consumption |
| Transportation_Mode | Mode of transportation |
| Consumption_Spend_per_Month | Monthly general consumption expenditure |
| Recycling_Habits | Frequency of recycling |
| Carbon_Emissions_kgCO2 | Target variable representing carbon emissions |

## 3. Data Quality Investigation

The original Kaggle dataset was compared with the converted CSV file.

Results:

- Original dataset records: 1,000
- Converted dataset records: 1,000
- Both datasets contain 9 columns.
- Column names and data types match.
- No missing values were identified.
- Both datasets contain identical records.

The converted dataset did not introduce or modify the target variable.

## 4. Initial Machine Learning Experiments

Three feature configurations were evaluated using the same 80:20 train-test split and random_state=42.

| Model Configuration | Test R² | Test MAE |
|---|---:|---:|
| Numerical Features Only | 0.6898 | 37.49 |
| Categorical Features Only | 0.2994 | 58.57 |
| Numerical + Categorical Features | 1.0000 | Approximately 0 |

The combined feature configuration reconstructed the target almost perfectly.

## 5. Reconstructed Carbon Emissions Formula

Investigation of the trained Linear Regression pipeline revealed an additive mathematical relationship.

The reconstructed formula is:

E = 82.5
    + 0.01 × Clothing Spend
    + 0.50 × Energy Usage
    + 0.05 × Water Usage
    + 0.005 × Consumption Spend
    + Food Contribution
    + Housing Contribution
    + Transportation Contribution
    + Recycling Contribution

Here, E represents estimated carbon emissions in kg CO2.

### 5.1 Food Contributions

| Food Type | Contribution |
|---|---:|
| Non-Vegetarian | 0 |
| Mixed | -10 |
| Vegan | -25 |
| Vegetarian | -20 |

### 5.2 Housing Contributions

| Housing Type | Contribution |
|---|---:|
| Apartment | 0 |
| Dormitory | -15 |
| Own_House | +15 |
| Shared_House | -7.5 |

### 5.3 Transportation Contributions

| Transportation Mode | Contribution |
|---|---:|
| Public_Transport | 0 |
| Bicycle | -20 |
| Car | +80 |
| Walking | -20 |

### 5.4 Recycling Contributions

| Recycling Habit | Contribution |
|---|---:|
| Always | 0 |
| Sometimes | +5 |
| Never | +12.5 |

**Note:** These categorical values are relative contributions using the selected reference categories. They are reconstructed from the fitted model and are not independently measured emission factors.

## 6. Formula Verification

A separate Python script, `verify_emission_formula.py`, was created to test the reconstructed formula against the complete dataset.

### Verification Results

| Metric | Result |
|---|---:|
| Total Records | 1,000 |
| Matching Records | 1,000 |
| Maximum Absolute Difference | 1.1369 × 10⁻¹³ |
| Mean Absolute Difference | 1.5760 × 10⁻¹⁴ |
| Formula Matches All Records | True |

The extremely small differences are caused by floating-point precision.

The reconstructed equation successfully reproduces all 1,000 target values.

## 7. Important Findings

The investigation identified the following:

1. The target variable has an almost perfectly deterministic linear relationship with all eight input features.
2. Numerical features explain a substantial portion of the target variation.
3. Categorical features provide additional predictive information.
4. Combining numerical and categorical features reproduces the target almost exactly.
5. The Linear Regression model is effectively recovering the mathematical relationship embedded in this dataset.

## 8. Dataset Limitations

The available Kaggle description does not explain:

- Whether emissions were independently measured.
- Which emission factors were used.
- How the target variable was originally calculated.
- Whether the records represent actual student surveys or simulated observations.

Therefore, the dataset's real-world measurement methodology remains unverified.

The perfect reconstruction result should not be interpreted as proof of real-world predictive accuracy.

## 9. Conclusion

The dataset provides a useful benchmark for understanding data preprocessing, categorical encoding, regression modelling and formula reconstruction.

However, its deterministic target relationship limits its suitability for demonstrating independent real-world carbon-emissions prediction.

GreenAudit will retain this dataset for baseline experiments while investigating additional independently measured or documented sustainability datasets.

## 10. Tools and Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Linear Regression
- Random Forest Regressor
- XGBoost
- Streamlit
- Matplotlib
