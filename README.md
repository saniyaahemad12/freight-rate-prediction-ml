# Freight Rate Prediction Using Machine Learning

## Project Overview

This project develops a machine learning regression model to predict freight load rates using historical shipment data.

The objective is to estimate freight prices based on shipment characteristics such as pickup location, delivery location, distance, equipment type, weight, and date.

The project covers data exploration, preprocessing, feature engineering, model experimentation, chronological validation, final prediction generation, and evaluation using the provided assessment scorer.

## Problem Statement

Freight pricing depends on multiple factors, including route distance, shipment characteristics, equipment requirements, and market conditions.

The goal of this project is to build a regression model that learns patterns from historical freight transactions and predicts rates for unseen shipments.

## Dataset Description

The assessment provides three primary datasets:

| Dataset | Description |
|---|---|
| `train_test.csv` | 48,000 labeled historical shipment records |
| `validation.csv` | 12,000 shipment records requiring predictions |
| `december_chart_inputs.csv` | 31 fixed shipment inputs for December 2025 visualization |
| `validation_predictions_template.csv` | Template for submitting predictions |

The training dataset contains shipment information and the target variable `posted_rate`.

### Data Quality Observations

During exploratory data analysis, the following observations were identified:

- Missing values were present in `weight` and `market_index`.
- Negative weight values were observed in both training and validation datasets.
- The target variable showed a right-skewed distribution with a small number of unusually high freight rates.
- Shipment distances varied considerably across records.
- Pickup and delivery locations contained multiple unique cities.

Negative weight values and high-rate observations were retained rather than automatically removed or modified. Missing numerical values were handled through median imputation in the modeling pipeline.

## Exploratory Data Analysis

Exploratory analysis was performed to understand:

- Target variable distribution.
- Shipment distance and weight patterns.
- Equipment-type distribution.
- Missing values and unusual observations.
- Correlation between numerical variables and freight rates.
- High-rate shipments and their characteristics.

One important finding was the strong relationship between shipment distance and posted freight rate.

## Feature Engineering

To maintain consistency across training, validation, and December chart datasets, the model uses features available in all three datasets.

### Numerical Features

- `distance`
- `weight`
- `month`
- `day_of_week`
- `day_of_month`

### Categorical Features

- `pickup`
- `delivery`
- `equipment`

Date-based features were extracted from the shipment date.

Features such as geographic coordinates, `market_index`, and `quote_signal` were not included in the final model because they were unavailable in the December chart input dataset.

## Data Preprocessing

The preprocessing pipeline includes:

- **Numerical features:** Median imputation and standard scaling.
- **Categorical features:** Most-frequent-value imputation and one-hot encoding.
- **Unseen categories:** Handled using `OneHotEncoder(handle_unknown="ignore")`.

Scikit-learn pipelines and a column transformer were used to keep preprocessing consistent during training and prediction.

## Model Development

Four approaches were evaluated:

1. Dummy Regressor — baseline model using the mean target value.
2. Random Forest Regressor — ensemble regression model.
3. Log-target Random Forest Regressor — Random Forest trained on the logarithmically transformed target.
4. Extra Trees Regressor — randomized tree ensemble.

### Logarithmic Target Transformation

The target variable showed a right-skewed distribution, with a relatively small number of very high freight rates.

To investigate whether this distribution affected model performance, an additional experiment used:

`log1p(posted_rate)`

After prediction, the inverse transformation was applied using:

`expm1(predictions)`

All evaluation metrics were calculated on the original dollar scale.

## Validation Strategy

A chronological holdout approach was selected to simulate predicting future freight rates using historical information.

| Dataset | Period | Records |
|---|---|---:|
| Training split | January–August 2025 | 38,477 |
| Validation split | September–October 2025 | 9,523 |

This approach preserves the time ordering of the data instead of randomly mixing earlier and later records.

### Evaluation Metrics

- **MAE (Mean Absolute Error):** Measures average absolute prediction error.
- **RMSE (Root Mean Squared Error):** Penalizes larger prediction errors more heavily.
- **R² (Coefficient of Determination):** Measures the proportion of target variance explained by the model.

## Model Comparison

All four models were evaluated using the same chronological split.

| Model | MAE ($) | RMSE ($) | R² |
|---|---:|---:|---:|
| Dummy Baseline | 1178.80 | 1526.23 | -0.0002 |
| Random Forest | 150.09 | 647.87 | 0.8198 |
| Log-target Random Forest | **133.41** | **637.61** | **0.8254** |
| Extra Trees | 154.01 | 665.53 | 0.8098 |

### Selected Model: Log-target Random Forest

The Log-target Random Forest achieved the lowest MAE and RMSE and the highest R² among the evaluated models.

It was therefore selected as the final model.

The final model was retrained on all 48,000 labeled training records before generating the external predictions.

### Feature Importance Analysis

A separate feature-importance analysis of the Random Forest model showed that distance was the dominant feature, accounting for approximately 92.81% of the model's reported feature importance.

Other contributing features included weight, month, equipment type, day of month, and day of week.

Feature importance indicates the model's reliance on individual features; it does not establish causation.

## Prediction Generation

The final trained pipeline generates predictions for:

1. All 12,000 records in `validation.csv`.
2. All 31 records in `december_chart_inputs.csv`.

For the log-target model, predictions are converted back to the original dollar scale using the inverse logarithmic transformation.

The validation predictions are saved as:

`validation_predictions.csv`

The December predictions are written to:

`data/december_chart_inputs.csv`

The December dataset represents a fixed shipment route:

- Pickup: Lexington
- Delivery: Fort Wayne
- Distance: 360 miles
- Equipment: Dry Van
- Weight: 32,000 lb
- Dates: December 1–31, 2025

Only the shipment date changes across these 31 inputs.

## December Prediction Visualization

The official assessment scorer generates the December prediction chart.

![December 2025 Predicted Freight Rates](scorer_results/candidate_december.png)

The chart visualizes the predicted freight rate for each day of December 2025 while keeping the shipment characteristics fixed.

## Official Scorer Validation

The provided assessment scorer was executed successfully.

Results:

- 12,000 final validation predictions accepted.
- 31 fixed December predictions accepted.
- December prediction chart generated successfully.

**Note:** The scorer validates prediction structure and constraints. Final hidden validation metrics are calculated by the assessment provider after submission.

## Project Structure

```text
freight-rate-prediction-ml/
│
├── data/
│   ├── train_test.csv
│   ├── validation.csv
│   ├── validation_predictions_template.csv
│   └── december_chart_inputs.csv
│
├── src/
│   ├── train.py
│   ├── inspect_data.py
│   ├── deep_dive.py
│   ├── weight_analysis.py
│   ├── feature_analysis.py
│   ├── validation_diagnostics.py
│   └── outlier_analysis.py
│
├── outputs/
│   ├── model_comparison.csv
│   ├── selected_model.json
│   ├── feature_importance.csv
│   ├── validation_diagnostics.csv
│   └── high_rate_records.csv
│
├── scorer_results/
│   └── candidate_december.png
│
├── validation_predictions.csv
├── requirements.txt
├── score.py
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/freight-rate-prediction-ml.git
cd freight-rate-prediction-ml
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Add the assessment datasets

Place the supplied CSV files inside the `data/` directory, retaining their original filenames.

### 5. Train the model and generate predictions

Run from the project root:

```bash
python src/train.py
```

### 6. Run the official scorer

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The scorer generates the December visualization inside `scorer_results/`.

## Limitations and Future Improvements

Although the selected model achieved promising chronological validation results, several areas could be explored further:

- Investigate unusual negative weight values and their underlying meaning.
- Improve predictions for rare, unusually high-rate shipments.
- Explore additional route-level and geographic features when consistently available.
- Experiment with gradient boosting models and hyperparameter optimization.
- Investigate richer temporal and market-related features.
- Evaluate model performance across different shipment distance and equipment segments.

## Conclusion

This project demonstrates an end-to-end machine learning workflow for freight rate prediction, from data exploration and preprocessing to model evaluation and final prediction generation.

The Log-target Random Forest achieved the best performance among the evaluated models, with a chronological validation MAE of **$133.41**, RMSE of **$637.61**, and R² of **0.8254**.

The final prediction files successfully passed the provided assessment scorer's structural and validation checks.

---

**Technologies Used:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Machine Learning, Regression, Feature Engineering, Data Analysis.
