# GreenAudit – Smart Sustainability Analytics

**An ML-powered sustainability analytics platform for understanding and estimating carbon emissions based on lifestyle and consumption patterns.**

## Project Overview

GreenAudit is a Python and Streamlit-based application that explores the relationship between individual lifestyle choices and carbon emissions.

It provides an interactive dashboard, a carbon emissions calculator, and machine learning-based predictions.

## Features

- Interactive sustainability dashboard.
- Carbon emissions calculator.
- Machine learning predictions using regression models.
- Data visualization and feature analysis.
- Dataset investigation and mathematical formula verification.
- Comparative evaluation of Linear Regression, Random Forest, and XGBoost.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Frontend | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Visualization | Matplotlib |
| Model Persistence | Joblib |

## Dataset

Source: [Campus Sustainability and Carbon Emissions Data – Kaggle](https://www.kaggle.com/datasets/zara2099/campus-sustainability-and-carbon-emissions-data)

The dataset contains 1,000 records and eight input features related to clothing expenditure, food habits, housing, energy, water, transportation, consumption, and recycling.

**Dataset limitation:** Investigation found that the target variable can be reconstructed almost exactly using a linear equation involving the eight input features. The dataset's original measurement methodology is not documented in the available description. Therefore, its results should not be interpreted as proof of real-world predictive accuracy.

See `DATASET_ANALYSIS.md` for the detailed investigation.

## Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/GreenAudit.git
cd GreenAudit

python -m venv venv
```

Activate the environment on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

## Project Structure

```text
GreenAudit/
├── data/
├── models/
├── notebooks/
├── utils/
├── app.py
├── train_model.py
├── investigate_formula.py
├── verify_emission_formula.py
├── DATASET_ANALYSIS.md
├── requirements.txt
└── README.md
```

## Deployment

The application is designed for deployment using Streamlit Community Cloud.

Live Demo: [Add your deployed Streamlit URL here]

## Future Improvements

- Integrate independently measured sustainability datasets.
- Improve model validation and generalization.
- Add explainable AI using SHAP.
- Develop personalized sustainability recommendations.
- Introduce comparisons between lifestyle scenarios.

