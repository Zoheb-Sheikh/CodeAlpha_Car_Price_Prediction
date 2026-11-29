# ============================================================
# CODEALPHA INTERNSHIP - TASK 3
# CAR PRICE PREDICTION WITH MACHINE LEARNING
# ============================================================

from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

CURRENT_YEAR = date.today().year
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Find the CSV beside this Python file, not relative to the
# terminal's current working directory.
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "car data.csv"
VISUALIZATIONS_DIR = BASE_DIR / "visualizations"
VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED_COLUMNS = [
    "Car_Name",
    "Year",
    "Selling_Price",
    "Present_Price",
    "Driven_kms",
    "Fuel_Type",
    "Selling_type",
    "Transmission",
    "Owner",
]

sns.set_theme(style="whitegrid")


def save_graph(filename):
    """Save the current Matplotlib figure as a high-resolution PNG."""
    output_path = VISUALIZATIONS_DIR / f"{filename}.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Visualization saved: {output_path}")
    plt.show()
    plt.close()


# ============================================================
# STEP 1: LOAD AND INSPECT THE DATASET
# ============================================================

print("=" * 65)
print("             CAR PRICE PREDICTION PROJECT")
print("=" * 65)

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}\n"
        "Place 'car data.csv' in the same folder as this Python file."
    )

df = pd.read_csv(DATA_FILE)

missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
if missing_columns:
    raise ValueError(
        "The dataset is missing required columns: "
        + ", ".join(missing_columns)
    )

# Keep only the columns used by this project, in a consistent order.
df = df[REQUIRED_COLUMNS].copy()

print("\nFIRST FIVE ROWS:")
print(df.head())

print("\nDATASET INFORMATION:")
df.info()

print("\nDATASET SHAPE:")
print(df.shape)

print("\nMISSING VALUES:")
print(df.isna().sum())

print("\nSTATISTICAL SUMMARY:")
print(df.describe(include="all"))


# ============================================================
# STEP 2: DATA UNDERSTANDING
# ============================================================

print("\n========== DATA UNDERSTANDING ==========")

print("\nNumerical columns:")
print(df.select_dtypes(include=np.number).columns.tolist())

print("\nCategorical columns:")
print(df.select_dtypes(include="object").columns.tolist())

print("\nUnique car names:", df["Car_Name"].nunique())

for column in ["Fuel_Type", "Transmission", "Selling_type", "Owner"]:
    print(f"\n{column} distribution:")
    print(df[column].value_counts(dropna=False))

print("\nExact duplicate rows:", df.duplicated().sum())
print("\nSelling price statistics:")
print(df["Selling_Price"].describe())


# ============================================================
# STEP 3: DATA CLEANING AND VALIDATION
# ============================================================

print("\n========== DATA CLEANING ==========")

df_clean = df.copy()

# Remove leading/trailing spaces from text values.
text_columns = df_clean.select_dtypes(include="object").columns
for column in text_columns:
    df_clean[column] = df_clean[column].str.strip()

# Treat blank text values as missing values.
for column in text_columns:
    df_clean[column] = df_clean[column].replace("", np.nan)

# Normalize category text so capitalization differences do not
# create separate categories or cause prediction-time mismatches.
df_clean["Car_Name"] = df_clean["Car_Name"].str.lower()

for column in ["Fuel_Type", "Selling_type", "Transmission"]:
    df_clean[column] = df_clean[column].str.title()

# Convert numeric columns explicitly; invalid text becomes NaN
# and is caught by the missing-value check below.
numeric_columns = [
    "Year",
    "Selling_Price",
    "Present_Price",
    "Driven_kms",
    "Owner",
]
for column in numeric_columns:
    df_clean[column] = pd.to_numeric(df_clean[column], errors="coerce")

missing_after_cleaning = df_clean.isna().sum()
if missing_after_cleaning.any():
    raise ValueError(
        "Missing or invalid values were found after cleaning:\n"
        + missing_after_cleaning[missing_after_cleaning > 0].to_string()
        + "\nPlease correct the source CSV before training."
    )

# Remove exact duplicate records only. Distinct rows with the same
# car name or measurements are retained.
duplicates_removed = int(df_clean.duplicated().sum())
df_clean = df_clean.drop_duplicates().copy()

# Validate values that cannot be valid in this dataset.
invalid_checks = {
    "Selling_Price <= 0": df_clean["Selling_Price"] <= 0,
    "Present_Price <= 0": df_clean["Present_Price"] <= 0,
    "Driven_kms < 0": df_clean["Driven_kms"] < 0,
    "Owner < 0": df_clean["Owner"] < 0,
    "Owner is not a whole number": (
        df_clean["Owner"] % 1 != 0
    ),
    "Year is not a whole number": (
        df_clean["Year"] % 1 != 0
    ),
    "Year outside 1900-current year": (
        (df_clean["Year"] < 1900) | (df_clean["Year"] > CURRENT_YEAR)
    ),
}

print("\nInvalid value counts:")
for label, condition in invalid_checks.items():
    print(f"{label}: {int(condition.sum())}")

if any(condition.any() for condition in invalid_checks.values()):
    raise ValueError(
        "The dataset contains invalid values. Review the counts above "
        "and correct the CSV before continuing."
    )

# Check required text categories are present and non-empty.
for column in ["Car_Name", "Fuel_Type", "Selling_type", "Transmission"]:
    if (df_clean[column].isna() | (df_clean[column] == "")).any():
        raise ValueError(f"Empty values found in {column}.")

print("\nOriginal dataset shape:", df.shape)
print("Cleaned dataset shape:", df_clean.shape)
print("Exact duplicate rows removed:", duplicates_removed)
print("DATA CLEANING COMPLETED!")


# ============================================================
# STEP 4: EXPLORATORY DATA ANALYSIS
# ============================================================

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# Selling price distribution
plt.figure(figsize=(8, 5))
sns.histplot(df_clean["Selling_Price"], kde=True, bins=30)
plt.title("Distribution of Selling Prices")
plt.xlabel("Selling Price (Lakhs)")
plt.ylabel("Number of Cars")
plt.tight_layout()
save_graph("selling_price_distribution")

# Present price vs selling price
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df_clean, x="Present_Price", y="Selling_Price")
plt.title("Present Price vs Selling Price")
plt.xlabel("Present Price (Lakhs)")
plt.ylabel("Selling Price (Lakhs)")
plt.tight_layout()
save_graph("present_price_vs_selling_price")

# Manufacturing year vs selling price
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df_clean, x="Year", y="Selling_Price")
plt.title("Manufacturing Year vs Selling Price")
plt.xlabel("Manufacturing Year")
plt.ylabel("Selling Price (Lakhs)")
plt.tight_layout()
save_graph("manufacturing_year_vs_selling_price")

# Driven kilometres vs selling price
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df_clean, x="Driven_kms", y="Selling_Price")
plt.title("Kilometres Driven vs Selling Price")
plt.xlabel("Kilometres Driven")
plt.ylabel("Selling Price (Lakhs)")
plt.tight_layout()
save_graph("kilometres_driven_vs_selling_price")

# Categorical comparisons
for column, title in [
    ("Fuel_Type", "Fuel Type vs Selling Price"),
    ("Transmission", "Transmission vs Selling Price"),
    ("Selling_type", "Selling Type vs Selling Price"),
]:
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df_clean, x=column, y="Selling_Price")
    plt.title(title)
    plt.xlabel(column.replace("_", " "))
    plt.ylabel("Selling Price (Lakhs)")
    plt.tight_layout()
    save_graph(f"{column.lower()}_vs_selling_price")

# Correlation heatmap for numeric columns
plt.figure(figsize=(10, 7))
correlation = df_clean.select_dtypes(include=np.number).corr()
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
)
plt.title("Correlation Heatmap")
plt.tight_layout()
save_graph("correlation_heatmap")

print("EDA COMPLETED!")


# ============================================================
# STEP 5: FEATURE ENGINEERING
# ============================================================

print("\n========== FEATURE ENGINEERING ==========")

df_model = df_clean.copy()

# Use the current calendar year consistently for all records.
df_model["Car_Age"] = CURRENT_YEAR - df_model["Year"]

# The original Year is represented through Car_Age.
df_model = df_model.drop(columns=["Year"])

X = df_model.drop(columns=["Selling_Price"])
y = df_model["Selling_Price"]

print("\nFeatures used:")
print(X.columns.tolist())
print("\nTarget: Selling_Price (Lakhs)")
print("\nFeature sample:")
print(X.head())


# ============================================================
# STEP 6: TRAIN-TEST SPLIT AND PREPROCESSING
# ============================================================

print("\n========== DATA PREPARATION ==========")

numerical_features = [
    "Present_Price",
    "Driven_kms",
    "Owner",
    "Car_Age",
]

categorical_features = [
    "Car_Name",
    "Fuel_Type",
    "Selling_type",
    "Transmission",
]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


def create_preprocessor():
    """Create a fresh preprocessing pipeline for each model."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )


print("DATA PREPARATION COMPLETED!")


# ============================================================
# STEP 7: TRAIN MACHINE LEARNING MODELS
# ============================================================

print("\n========== MODEL TRAINING ==========")

linear_model = Pipeline(
    steps=[
        ("preprocessor", create_preprocessor()),
        ("regressor", LinearRegression()),
    ]
)

random_forest_model = Pipeline(
    steps=[
        ("preprocessor", create_preprocessor()),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]
)

linear_model.fit(X_train, y_train)
print("Linear Regression trained successfully.")

random_forest_model.fit(X_train, y_train)
print("Random Forest trained successfully.")


# ============================================================
# STEP 8: MODEL EVALUATION AND COMPARISON
# ============================================================

print("\n========== MODEL EVALUATION ==========")

linear_predictions = linear_model.predict(X_test)
random_forest_predictions = random_forest_model.predict(X_test)


def evaluate_model(actual, predicted, model_name):
    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    r2 = r2_score(actual, predicted)

    print(f"\n{model_name} results")
    print("-" * 40)
    print(f"MAE: {mae:.3f} lakhs")
    print(f"MSE: {mse:.3f}")
    print(f"RMSE: {rmse:.3f} lakhs")
    print(f"R2 Score: {r2:.3f}")

    return {
        "Model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2,
    }


results_df = pd.DataFrame(
    [
        evaluate_model(y_test, linear_predictions, "Linear Regression"),
        evaluate_model(y_test, random_forest_predictions, "Random Forest"),
    ]
)

print("\nMODEL COMPARISON:")
print(results_df.round(3).to_string(index=False))

# Select the model with the lowest RMSE on the held-out test set.
# For a more rigorous comparison, use cross-validation or a separate
# validation set for model selection and reserve the test set for final
# evaluation.
best_index = results_df["RMSE"].idxmin()
best_model_name = results_df.loc[best_index, "Model"]

if best_model_name == "Linear Regression":
    best_model = linear_model
    best_predictions = linear_predictions
else:
    best_model = random_forest_model
    best_predictions = random_forest_predictions

print("\nBest model based on test RMSE:", best_model_name)


# ============================================================
# STEP 9: PREDICTION VISUALIZATIONS
# ============================================================

print("\n========== PREDICTION VISUALIZATION ==========")


def plot_actual_vs_predicted(actual, predicted, model_name):
    plt.figure(figsize=(8, 6))
    plt.scatter(actual, predicted, alpha=0.7)

    lower = min(float(actual.min()), float(np.min(predicted)))
    upper = max(float(actual.max()), float(np.max(predicted)))

    plt.plot([lower, upper], [lower, upper], linestyle="--")
    plt.title(f"{model_name}: Actual vs Predicted")
    plt.xlabel("Actual Price (Lakhs)")
    plt.ylabel("Predicted Price (Lakhs)")
    plt.tight_layout()

    filename = f"{model_name.lower().replace(' ', '_')}_actual_vs_predicted"
    save_graph(filename)


plot_actual_vs_predicted(
    y_test, linear_predictions, "Linear Regression"
)
plot_actual_vs_predicted(
    y_test, random_forest_predictions, "Random Forest"
)

residuals = y_test - best_predictions

plt.figure(figsize=(8, 6))
sns.histplot(residuals, kde=True, bins=20)
plt.title(f"Residual Distribution - {best_model_name}")
plt.xlabel("Actual Price - Predicted Price (Lakhs)")
plt.ylabel("Frequency")
plt.tight_layout()
save_graph("best_model_residual_distribution")


# ============================================================
# STEP 10: PERMUTATION FEATURE IMPORTANCE
# ============================================================

print("\n========== FEATURE IMPORTANCE ==========")

importance_result = permutation_importance(
    best_model,
    X_test,
    y_test,
    n_repeats=20,
    random_state=RANDOM_STATE,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)

importance_df = pd.DataFrame(
    {
        "Feature": X.columns,
        "Importance": importance_result.importances_mean,
        "Std": importance_result.importances_std,
    }
).sort_values("Importance", ascending=False)

print("\nPermutation feature importance:")
print(importance_df.round(4).to_string(index=False))

plt.figure(figsize=(10, 6))
sns.barplot(data=importance_df, x="Importance", y="Feature")
plt.title(f"Permutation Feature Importance - {best_model_name}")
plt.xlabel("Decrease in model score when feature is shuffled")
plt.ylabel("Feature")
plt.tight_layout()
save_graph("permutation_feature_importance")

print(
    "\nNote: A negative permutation importance can occur when shuffling "
    "a feature slightly improves test performance. It is not a coding error."
)


# ============================================================
# STEP 11: PREDICT THE PRICE OF A NEW CAR
# ============================================================

print("\n========== NEW CAR PRICE PREDICTION ==========")
print("Selected model:", best_model_name)


def get_float(prompt):
    value = float(input(prompt).strip())
    if not np.isfinite(value):
        raise ValueError("Please enter a finite numeric value.")
    return value


def get_int(prompt):
    raw_value = input(prompt).strip()
    # Reject values such as '2.5' instead of silently rounding them.
    value = int(raw_value)
    return value


def predict_new_car():
    print("\nEnter car details.")
    print("IMPORTANT: Price values must be entered in lakhs.")
    print("Example: enter 5.5 for ₹5.5 lakh, not 550000.")

    try:
        present_price = get_float("Current/ex-showroom price (Lakhs): ")
        driven_kms = get_float("Kilometres driven: ")
        car_name = input("Car model/name (e.g. city, swift): ").strip().lower()
        fuel_type = input("Fuel type (Petrol/Diesel/CNG): ").strip().title()
        selling_type = input(
            "Selling type (Dealer/Individual): "
        ).strip().title()
        transmission = input(
            "Transmission (Manual/Automatic): "
        ).strip().title()
        owner = get_int("Number of previous owners: ")
        year = get_int("Manufacturing year: ")

        if present_price <= 0:
            raise ValueError("Present price must be greater than zero.")

        if driven_kms < 0:
            raise ValueError("Kilometres driven cannot be negative.")

        if owner < 0:
            raise ValueError("Number of previous owners cannot be negative.")

        # Restrict extrapolation to the ranges represented in training data.
        price_min = float(df_clean["Present_Price"].min())
        price_max = float(df_clean["Present_Price"].max())
        if not price_min <= present_price <= price_max:
            raise ValueError(
                f"Present price must be between {price_min:.2f} and "
                f"{price_max:.2f} lakhs, the range in this dataset."
            )

        kms_min = int(df_clean["Driven_kms"].min())
        kms_max = int(df_clean["Driven_kms"].max())
        if not kms_min <= driven_kms <= kms_max:
            raise ValueError(
                f"Kilometres driven must be between {kms_min:,} and "
                f"{kms_max:,}, the range in this dataset."
            )

        known_owners = sorted(df_clean["Owner"].unique().tolist())
        if owner not in known_owners:
            raise ValueError(
                "Previous-owner count must be one of the values represented "
                f"in this dataset: {known_owners}."
            )

        year_min = int(df_clean["Year"].min())
        year_max = int(df_clean["Year"].max())
        if not year_min <= year <= year_max:
            raise ValueError(
                f"Manufacturing year must be between {year_min} and {year_max}. "
                "This dataset does not contain examples outside that range."
            )

        if not car_name:
            raise ValueError("Car model/name cannot be blank.")

        valid_fuel_types = set(df_clean["Fuel_Type"].unique())
        if fuel_type not in valid_fuel_types:
            raise ValueError(
                f"Fuel type must be one of: {sorted(valid_fuel_types)}."
            )

        valid_selling_types = set(df_clean["Selling_type"].unique())
        if selling_type not in valid_selling_types:
            raise ValueError(
                f"Selling type must be one of: {sorted(valid_selling_types)}."
            )

        valid_transmissions = set(df_clean["Transmission"].unique())
        if transmission not in valid_transmissions:
            raise ValueError(
                f"Transmission must be one of: {sorted(valid_transmissions)}."
            )

        known_car_names = set(df_clean["Car_Name"].unique())
        if car_name not in known_car_names:
            print(
                "\nWarning: This car name was not present in the training data. "
                "The model will treat it as an unseen category, so the "
                "car-name-specific effect cannot be learned."
            )

        new_car = pd.DataFrame(
            {
                "Car_Name": [car_name],
                "Present_Price": [present_price],
                "Driven_kms": [driven_kms],
                "Fuel_Type": [fuel_type],
                "Selling_type": [selling_type],
                "Transmission": [transmission],
                "Owner": [owner],
                "Car_Age": [CURRENT_YEAR - year],
            },
            columns=X.columns,
        )

        predicted_price = float(best_model.predict(new_car)[0])

        print("\n========== PREDICTION RESULT ==========")
        print("Selected model:", best_model_name)
        print(f"Estimated selling price: {max(0.0, predicted_price):.2f} lakhs")
        print(
            "This is a model estimate, not a guaranteed market price. "
            "The dataset covers a limited set of cars and years."
        )

    except (ValueError, TypeError) as error:
        print("\nInput error:", error)
        print(
            "Please run the script again and enter values within the "
            "dataset's supported ranges."
        )


choice = input(
    "\nWould you like to predict a new car price? (yes/no): "
).strip().lower()

if choice in {"yes", "y"}:
    predict_new_car()
elif choice in {"no", "n"}:
    print("\nNew car prediction skipped.")
else:
    print("\nUnrecognized choice. New car prediction skipped.")


# ============================================================
# STEP 12: FINAL PROJECT SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("                    PROJECT COMPLETED")
print("=" * 65)

print("Original dataset records:", len(df))
print("Cleaned dataset records:", len(df_clean))
print("Duplicate records removed:", duplicates_removed)
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Best performing model:", best_model_name)

print("\nFinal model performance:")
print(
    results_df.loc[
        results_df["Model"] == best_model_name
    ].round(3).to_string(index=False)
)

print("\nDataset limitations:")
print("- The dataset does not include horsepower or fuel-efficiency mileage.")
print("- Driven_kms represents total distance driven.")
print("- Predictions outside the dataset's feature ranges are restricted.")
print("- Test-set metrics describe this split, not guaranteed future accuracy.")
print("- Model selection uses test RMSE; cross-validation would provide a")
print("  more rigorous model-selection process.")

print("\nThank you for using the Car Price Prediction System!")
print("=" * 65)
