# 🚗 Car Price Prediction with Machine Learning

### CodeAlpha Internship — Task 3

A Python-based machine learning project that predicts the estimated selling price of a used car using vehicle details such as its current price, age, kilometres driven, fuel type, transmission, seller type, and previous-owner count.

The project demonstrates a complete regression workflow: data inspection, cleaning, exploratory data analysis, feature engineering, preprocessing, model training, evaluation, model comparison, feature-importance analysis, and prediction for a new car.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Objectives](#-objectives)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Data Cleaning and Validation](#-data-cleaning-and-validation)
- [Exploratory Data Analysis](#-exploratory-data-analysis-eda)
- [Feature Engineering](#-feature-engineering)
- [Data Preprocessing](#-data-preprocessing)
- [Machine Learning Models](#-machine-learning-models)
- [Model Evaluation](#-model-evaluation)
- [Model Comparison and Selection](#-model-comparison-and-selection)
- [Permutation Feature Importance](#-permutation-feature-importance)
- [Predicting the Price of a New Car](#-predicting-the-price-of-a-new-car)
- [Project Structure](#-project-structure)
- [Installation and Setup](#-installation-and-setup)
- [How to Run](#-how-to-run)
- [Technologies and Libraries](#-technologies-and-libraries)
- [Results](#-results)
- [Limitations](#-limitations)
- [Possible Improvements](#-possible-improvements)
- [Author](#-author)

---

## 📖 Project Overview

The price of a used car depends on several factors, including its original/current market price, age, usage, fuel type, transmission, and ownership history. Estimating a reasonable resale price manually can be difficult because these factors interact with one another.

This project applies supervised machine learning regression techniques to estimate a car's selling price from historical vehicle data.

Two regression algorithms are trained and evaluated:

1. **Linear Regression**
2. **Random Forest Regression**

Their performance is compared using common regression evaluation metrics. The script then selects the model with the lower test-set Root Mean Squared Error (RMSE) for the interactive new-car prediction demonstration.

The predicted price is an estimate based on patterns in the supplied dataset. It should not be treated as a guaranteed market valuation.

## 🎯 Objectives

The main objectives of this project are to:

- Load and inspect a used-car dataset using Pandas.
- Identify missing values, invalid values, and exact duplicate records.
- Clean and validate the data before model training.
- Explore relationships between vehicle features and selling price.
- Create a useful feature representing the age of each car.
- Encode categorical variables and scale numerical variables.
- Train Linear Regression and Random Forest Regression models.
- Evaluate and compare model performance.
- Visualize actual and predicted prices and analyze residuals.
- Estimate feature importance using permutation importance.
- Accept details for a new car and produce an estimated selling price.

---

## 📊 Dataset

The script expects a CSV file named **`car data.csv`** in the same directory as `car_price_prediction.py`.

The dataset must contain the following columns:

| Column | Description | Role |
|---|---|---|
| `Car_Name` | Name or model of the car | Input feature |
| `Year` | Manufacturing year | Used to derive car age |
| `Selling_Price` | Selling price of the car, in lakhs | Target variable |
| `Present_Price` | Current/ex-showroom price, in lakhs | Input feature |
| `Driven_kms` | Total distance driven in kilometres | Input feature |
| `Fuel_Type` | Fuel category, such as Petrol, Diesel, or CNG | Input feature |
| `Selling_type` | Seller category, such as Dealer or Individual | Input feature |
| `Transmission` | Transmission type, such as Manual or Automatic | Input feature |
| `Owner` | Number of previous owners | Input feature |

### Target variable

The target variable is:

```text
Selling_Price
```

The model learns to estimate this value from the other vehicle attributes.

### Dataset placement

Keep the dataset beside the Python script:

```text
Car-Price-Prediction/
├── car_price_prediction.py
└── car data.csv
```

The script checks that all required columns are present. If the file or required columns are missing, it stops and displays an explanatory error.

> **Dataset note:** Include the dataset in your GitHub repository only if its licence and source permit redistribution. If redistribution is not permitted, provide the original dataset source and explain where users should place the CSV file. Do not claim a dataset source unless you have verified it.

---

## 🔄 Project Workflow

The project follows these main stages:

```text
             Dataset (car data.csv)
                       |
                       v
              Load and Inspect Data
                       |
                       v
              Data Cleaning and
                  Validation
                       |
                       v
           Exploratory Data Analysis
                       |
                       v
                Feature Engineering
                       |
                       v
                Train-Test Split
                       |
                       v
               Data Preprocessing
             /                 \
            v                   v
     Linear Regression    Random Forest
            \                   /
             \                 /
              v               v
                Model Evaluation
                       |
                       v
                Model Comparison
                       |
                       v
              Select Lower-RMSE Model
                       |
             +---------+----------+
             |                    |
             v                    v
       Visualizations       New-Car Prediction
             |                    |
             +---------+----------+
                       |
                       v
                 Final Summary
```

---

## 🧹 Data Cleaning and Validation

Before training, the script performs several data-quality checks.

### 1. Text cleaning

- Removes leading and trailing whitespace from text values.
- Converts blank text values into missing values.
- Normalizes car names to lowercase to avoid treating capitalization differences as separate categories.
- Standardizes the capitalization of fuel type, seller type, and transmission values.

### 2. Numeric conversion

The following columns are explicitly converted to numeric types:

- `Year`
- `Selling_Price`
- `Present_Price`
- `Driven_kms`
- `Owner`

Values that cannot be converted are treated as invalid and reported during validation.

### 3. Missing-value validation

The script checks all selected columns for missing values after cleaning. If missing or invalid values remain, it stops and asks for the source CSV to be corrected rather than silently training on incomplete data.

### 4. Duplicate handling

Only **exact duplicate rows** are removed.

Rows that share the same car name or measurements are not automatically considered duplicates. Two separate vehicle records can legitimately have identical feature values.

### 5. Invalid-value checks

The script checks for:

- Selling prices less than or equal to zero.
- Present prices less than or equal to zero.
- Negative kilometres driven.
- Negative previous-owner counts.
- Non-integer owner counts.
- Non-integer manufacturing years.
- Manufacturing years earlier than 1900 or later than the current calendar year.

Invalid records cause the script to stop so the source data can be reviewed.

---

## 📈 Exploratory Data Analysis (EDA)

Exploratory Data Analysis is used to understand the dataset and examine how different vehicle attributes relate to selling price.

The project generates and saves the following visualizations in the `visualizations/` directory.

| No. | Visualization | Purpose |
|---:|---|---|
| 1 | Selling Price Distribution | Examines the distribution of car selling prices. |
| 2 | Present Price vs Selling Price | Explores the relationship between current price and selling price. |
| 3 | Manufacturing Year vs Selling Price | Examines how manufacturing year relates to resale value. |
| 4 | Kilometres Driven vs Selling Price | Explores the relationship between vehicle usage and selling price. |
| 5 | Fuel Type vs Selling Price | Compares selling-price distributions across fuel categories. |
| 6 | Transmission vs Selling Price | Compares selling-price distributions for transmission types. |
| 7 | Selling Type vs Selling Price | Compares selling prices for different seller categories. |
| 8 | Correlation Heatmap | Displays correlations among numerical columns. |
| 9 | Linear Regression: Actual vs Predicted | Compares actual test prices with Linear Regression predictions. |
| 10 | Random Forest: Actual vs Predicted | Compares actual test prices with Random Forest predictions. |
| 11 | Best Model Residual Distribution | Examines the distribution of prediction errors for the selected model. |
| 12 | Permutation Feature Importance | Shows how shuffling each input feature affects model performance. |

All graphs are saved as high-resolution PNG files at 300 DPI.

The actual-versus-predicted plots include a diagonal reference line. Points closer to this line represent predictions closer to the corresponding actual values.

---

## 🛠️ Feature Engineering

The original manufacturing year is transformed into a new feature called `Car_Age`.

The calculation is:

```python
Car_Age = CURRENT_YEAR - Year
```

Here, `CURRENT_YEAR` is obtained from Python's date utilities when the script runs.

After creating `Car_Age`, the original `Year` column is removed from the model input features.

This allows the model to use the age of the car directly rather than the calendar year in which it was manufactured.

### Model input features

The final model uses:

**Numerical features**
- `Present_Price`
- `Driven_kms`
- `Owner`
- `Car_Age`

**Categorical features**
- `Car_Name`
- `Fuel_Type`
- `Selling_type`
- `Transmission`

**Target**
- `Selling_Price`

---

## ⚙️ Data Preprocessing

The project uses Scikit-learn's `ColumnTransformer` and `Pipeline` to apply preprocessing consistently.

### Numerical preprocessing — StandardScaler

`StandardScaler` standardizes numerical features by removing the training-set mean and scaling to unit variance.

It is applied to:

- `Present_Price`
- `Driven_kms`
- `Owner`
- `Car_Age`

Scaling is particularly useful for models that are sensitive to feature scales. Random Forest does not generally require scaling, but using a consistent preprocessing structure makes the two pipelines straightforward to compare.

### Categorical preprocessing — OneHotEncoder

`OneHotEncoder` converts categorical values into numerical indicator columns.

It is applied to:

- `Car_Name`
- `Fuel_Type`
- `Selling_type`
- `Transmission`

The encoder uses:

```python
OneHotEncoder(handle_unknown="ignore")
```

This allows the prediction pipeline to process an unseen category without failing. However, an unseen car name has no learned car-name-specific effect in the trained model.

### Train-test split

The dataset is divided into:

| Dataset portion | Percentage |
|---|---:|
| Training set | 80% |
| Testing set | 20% |

The split uses:

```python
random_state=42
```

This makes the split reproducible when the dataset and environment remain unchanged.

The preprocessing steps are part of each model's Scikit-learn pipeline. They are fitted on the training data, helping prevent preprocessing leakage from the test set.

---

## 🤖 Machine Learning Models

Two supervised regression algorithms are used.

### 1. Linear Regression

Linear Regression is used as a baseline model. It estimates a linear relationship between the input features and the target variable.

It provides a useful reference point for evaluating whether a more complex model improves prediction performance.

### 2. Random Forest Regression

Random Forest Regression is an ensemble learning method that combines predictions from multiple decision trees.

The implementation uses:

```python
RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
```

- `n_estimators=200`: Uses 200 decision trees.
- `random_state=42`: Makes the model's random behavior reproducible.
- `n_jobs=-1`: Uses available CPU cores for parallel processing.

Random Forest can learn non-linear relationships and interactions between features.

---

## 📏 Model Evaluation

Both models are evaluated on the held-out test set using four regression metrics.

### 1. Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted prices.

```text
MAE = average(|Actual Price - Predicted Price|)
```

A lower MAE indicates smaller average absolute prediction errors.

### 2. Mean Squared Error (MSE)

MSE measures the average squared difference between actual and predicted values.

```text
MSE = average((Actual Price - Predicted Price)²)
```

Larger errors receive a greater penalty because the differences are squared.

### 3. Root Mean Squared Error (RMSE)

RMSE is the square root of MSE.

```text
RMSE = sqrt(MSE)
```

RMSE is expressed in the same unit as the target variable, which is lakhs in this dataset. A lower RMSE generally indicates better predictive performance.

### 4. R² Score

R² measures how well the model explains variation in the target variable relative to a mean-based baseline.

A higher R² is generally preferable. It can be negative when the model performs worse than the baseline on the evaluated data.

### Model comparison table

The program prints a comparison table containing:

| Model | MAE | MSE | RMSE | R² Score |
|---|---:|---:|---:|---:|
| Linear Regression | Generated when run | Generated when run | Generated when run | Generated when run |
| Random Forest | Generated when run | Generated when run | Generated when run | Generated when run |

**Important:** The values are calculated from the dataset at runtime. Update this table with the actual output from your own run before publishing the repository. Do not insert assumed or example scores as if they were measured results.

---

## 🏆 Model Comparison and Selection

The script compares the test-set RMSE values of Linear Regression and Random Forest Regression.

The model with the lower RMSE is selected:

```python
best_index = results_df["RMSE"].idxmin()
```

The selected model is then used for:

- Residual analysis.
- Permutation feature importance.
- Interactive new-car price prediction.

### Evaluation methodology note

In this version, the held-out test set is used both to compare the two models and to report their performance. This is a simple approach for an instructional project, but it means the test set is involved in model selection.

For a more rigorous evaluation, use cross-validation or a separate validation set to select the model, then evaluate the selected model once on an untouched test set. The reported test metrics should be interpreted as results for the particular split, not as a guarantee of future performance.

---

## 🔍 Permutation Feature Importance

The project uses Scikit-learn's `permutation_importance` to estimate how much each original input feature contributes to predictive performance.

The method works by:

1. Measuring the model's baseline score on the test data.
2. Shuffling the values of one feature.
3. Measuring the score again.
4. Calculating how much the score changes.
5. Repeating the process to estimate average importance and variation.

The project uses:

```python
scoring="neg_root_mean_squared_error"
n_repeats=20
```

A larger positive importance generally indicates that shuffling the feature makes model performance worse.

A negative importance can occur when shuffling a feature slightly improves the score. This can happen because of sampling variation or because the feature contributes little useful information.

Permutation importance indicates predictive usefulness for this fitted model and evaluation dataset. It does not establish that a feature causes a change in car price.

---

## 🚘 Predicting the Price of a New Car

After model evaluation, the program asks:

```text
Would you like to predict a new car price? (yes/no):
```

If the user chooses `yes`, the program requests:

- Current/ex-showroom price in lakhs.
- Kilometres driven.
- Car name/model.
- Fuel type.
- Selling type.
- Transmission.
- Number of previous owners.
- Manufacturing year.

### Input example

The program expects price values in lakhs.

For example:

```text
5.5
```

means ₹5.5 lakh. Do not enter `550000` for ₹5.5 lakh.

### Input validation

Before prediction, the script checks that:

- Present price is positive and within the dataset's observed range.
- Kilometres driven is non-negative and within the dataset's observed range.
- Previous-owner count is represented in the dataset.
- Manufacturing year is within the dataset's observed year range.
- Car name is not blank.
- Fuel type, selling type, and transmission match categories in the dataset.

If the car name is not found in the training data, the script displays a warning. The encoder can handle the unseen category, but the model cannot learn a car-name-specific effect for it.

The selected model then returns an estimated selling price in lakhs.

> The result is a machine learning estimate based on the training data, not a guaranteed selling price or professional vehicle valuation.

---

## 📁 Project Structure

The recommended GitHub repository structure is:

```text
Car-Price-Prediction/
│
├── car_price_prediction.py
├── car data.csv
├── README.md
├── requirements.txt
│
└── visualizations/
    ├── selling_price_distribution.png
    ├── present_price_vs_selling_price.png
    ├── manufacturing_year_vs_selling_price.png
    ├── kilometres_driven_vs_selling_price.png
    ├── fuel_type_vs_selling_price.png
    ├── transmission_vs_selling_price.png
    ├── selling_type_vs_selling_price.png
    ├── correlation_heatmap.png
    ├── linear_regression_actual_vs_predicted.png
    ├── random_forest_actual_vs_predicted.png
    ├── best_model_residual_distribution.png
    └── permutation_feature_importance.png
```

The `visualizations/` directory is created automatically when the Python script runs. The PNG files are saved there.

---

## 💻 Installation and Setup

### Prerequisites

- Python 3.9 or later.
- pip (Python package installer).
- The required CSV dataset.
- A code editor or terminal, such as Visual Studio Code.

### Step 1: Clone the repository

```bash
git clone <your-github-repository-url>
```

Move into the project directory:

```bash
cd Car-Price-Prediction
```

Replace the placeholder repository URL with your actual GitHub repository URL.

### Step 2: Create a virtual environment (recommended)

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

The `requirements.txt` file contains:

```text
numpy
pandas
matplotlib
seaborn
scikit-learn
```

### Step 4: Add the dataset

Place the file named `car data.csv` in the same directory as `car_price_prediction.py`.

Check that the CSV contains all nine required columns listed in the Dataset section.

---

## ▶️ How to Run

Run the following command from the project directory:

```bash
python car_price_prediction.py
```

The program will:

1. Load and inspect the dataset.
2. Clean and validate the data.
3. Display exploratory information.
4. Generate and save EDA graphs.
5. Create the car-age feature.
6. Split the data into training and testing sets.
7. Train both regression models.
8. Print model evaluation metrics and comparison.
9. Generate prediction and residual plots.
10. Calculate permutation feature importance.
11. Ask whether to predict the price of a new car.
12. Print a final project summary.

The graph windows may need to be closed before the script continues to the next graph, depending on your Matplotlib environment.

---

## 📌 Results

When the program runs successfully, it reports:

- Original and cleaned dataset record counts.
- Number of exact duplicate records removed.
- Number of training and testing records.
- MAE, MSE, RMSE, and R² for both models.
- The model selected using the lower test RMSE.
- Permutation feature importance values.
- The estimated selling price when new-car prediction is requested.

### Add your measured results here before publishing

After running the script with your dataset, you can replace this section with your actual output. For example, report the selected model and its measured MAE, RMSE, and R² score. Make clear that these metrics come from the particular 80/20 split used in the run.

Do not claim a particular model is best until you have checked the output produced by your own execution.

---

## ⚠️ Limitations

This project has some limitations:

- The model's performance depends on the quality, size, and coverage of the supplied dataset.
- The dataset does not include every factor that affects a used car's market value, such as vehicle condition, accident history, service history, location, horsepower, or detailed fuel-efficiency information.
- The evaluation metrics describe the selected test split and do not guarantee performance on future or different vehicle data.
- The current script uses test-set RMSE for model selection; a validation set or cross-validation would provide a more rigorous selection process.
- The prediction function restricts selected numeric inputs to ranges represented in the dataset. Predictions outside those ranges are not supported by the interactive interface.
- An unseen car name can be processed by the encoder, but its specific effect cannot be learned from the training data.
- The estimated price should be treated as an educational model output, not as a guaranteed market price.

---

## 🚀 Possible Improvements

The project could be extended in future versions by:

- Using cross-validation for more reliable model comparison.
- Tuning Random Forest hyperparameters with `GridSearchCV` or `RandomizedSearchCV`.
- Testing additional regression algorithms, such as Decision Tree, Gradient Boosting, or other suitable estimators.
- Evaluating performance on a larger and more diverse dataset.
- Investigating outliers and skewed target distributions.
- Adding more informative vehicle features, if reliable data is available.
- Saving the trained pipeline with `joblib` so it can be reused without retraining.
- Building a simple web interface for entering car details and viewing predictions.
- Monitoring prediction errors on new data to assess whether the model remains useful.

These are possible future enhancements; they are not claimed as features already implemented in the current script.

---

## 🧰 Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset loading, inspection, and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualizations |
| Scikit-learn | Preprocessing, model training, and evaluation |

---

## 👤 Author

**Project:** Car Price Prediction with Machine Learning  
**Internship:** CodeAlpha Internship  
**Task:** Task 3 — Car Price Prediction

---

## 📄 License

No license is specified for this project by default. If you want others to reuse or modify your code, add a suitable open-source license after checking that you have the rights to license all included materials. The dataset may have separate terms from the source code.
