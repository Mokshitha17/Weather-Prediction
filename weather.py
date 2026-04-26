#!/usr/bin/env python
# coding: utf-8

# # Weather Prediction using Ridge Regression
# Data source: https://www.ncdc.noaa.gov/cdo-web/search

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

# ── 1. Load data ──────────────────────────────────────────────────────────────
weather = pd.read_csv("local_weather.csv", index_col="DATE")
print("=== Raw weather data (first 5 rows) ===")
print(weather.head())

# ── 2. Missing-value summary ───────────────────────────────────────────────────
print("\n=== Missing value fraction per column ===")
print(weather.apply(pd.isnull).sum() / weather.shape[0])

# ── 3. Select core columns ─────────────────────────────────────────────────────
core_weather = weather[["PRCP", "SNOW", "SNWD", "TMAX", "TMIN"]].copy()
core_weather.columns = ["precip", "snow", "snow_depth", "temp_max", "temp_min"]

print("\n=== Missing values in core columns ===")
print(core_weather.apply(pd.isnull).sum())

print("\n=== Snow value counts ===")
print(core_weather["snow"].value_counts())

print("\n=== Snow depth value counts ===")
print(core_weather["snow_depth"].value_counts())

# Drop snow & snow_depth (mostly zero / sparse)
del core_weather["snow"]
del core_weather["snow_depth"]

# ── 4. Handle missing precipitation ───────────────────────────────────────────
print("\n=== Rows with missing precip ===")
print(core_weather[pd.isnull(core_weather["precip"])])

print("\n=== Precip value distribution ===")
print(core_weather["precip"].value_counts() / core_weather.shape[0])

core_weather["precip"] = core_weather["precip"].fillna(0)

# ── 5. Handle missing temp values ─────────────────────────────────────────────
print("\n=== Rows with missing temp_min ===")
print(core_weather[pd.isnull(core_weather["temp_min"])])

# Forward-fill remaining NaNs
core_weather = core_weather.ffill()

print("\n=== Missing values after ffill ===")
print(core_weather.apply(pd.isnull).sum())

# Check for sentinel 9999 missing values
print("\n=== Count of 9999 sentinel values ===")
print(core_weather.apply(lambda x: (x == 9999).sum()))

print("\n=== Column data types ===")
print(core_weather.dtypes)

# ── 6. Convert index to DatetimeIndex ─────────────────────────────────────────
core_weather.index = pd.to_datetime(core_weather.index)
print("\n=== Index after datetime conversion ===")
print(core_weather.index)

# ── 7. Visualise temp_max / temp_min ──────────────────────────────────────────
core_weather[["temp_max", "temp_min"]].plot(title="Daily Max & Min Temperature")
plt.tight_layout()
plt.show()

print("\n=== Records per year ===")
print(core_weather.index.year.value_counts().sort_index())

# Precipitation over time
core_weather["precip"].plot(title="Daily Precipitation")
plt.tight_layout()
plt.show()

# Annual total precipitation
core_weather.groupby(core_weather.index.year).apply(
    lambda x: x["precip"].sum()
).plot(title="Annual Total Precipitation")
plt.tight_layout()
plt.show()

# ── 8. Create target (next-day temp_max) ──────────────────────────────────────
core_weather["target"] = core_weather.shift(-1)["temp_max"]
core_weather = core_weather.iloc[:-1, :].copy()   # drop last row (NaN target)

print("\n=== Core weather with target (first 5 rows) ===")
print(core_weather.head())

# ── 9. Initial Ridge model ────────────────────────────────────────────────────
reg = Ridge(alpha=0.1)
predictors = ["precip", "temp_max", "temp_min"]

train = core_weather.loc[:"2020-12-31"]
test  = core_weather.loc["2021-01-01":]

print(f"\nTraining rows : {len(train)}")
print(f"Testing  rows : {len(test)}")

reg.fit(train[predictors], train["target"])
predictions = reg.predict(test[predictors])

mse = mean_squared_error(test["target"], predictions)
print(f"\n=== Initial MSE: {mse:.4f} ===")

combined = pd.concat(
    [test["target"], pd.Series(predictions, index=test.index)], axis=1
)
combined.columns = ["actual", "predictions"]

print("\n=== Predictions vs Actual (first 5 rows) ===")
print(combined.head())

combined.plot(title="Actual vs Predicted Temp Max (Initial Model)")
plt.tight_layout()
plt.show()

print("\n=== Ridge coefficients (initial) ===")
print(dict(zip(predictors, reg.coef_)))

# ── 10. Feature engineering ───────────────────────────────────────────────────
core_weather["month_max"]     = core_weather["temp_max"].rolling(30).mean()
core_weather["month_day_max"] = core_weather["month_max"] / core_weather["temp_max"]
core_weather["max_min"]       = core_weather["temp_max"] / core_weather["temp_min"]

core_weather = core_weather.iloc[30:, :].copy()  # drop NaN rows from rolling

# ── 11. Prediction helper ─────────────────────────────────────────────────────
def create_predictions(predictors, core_weather, reg):
    train = core_weather.loc[:"2020-12-31"]
    test  = core_weather.loc["2021-01-01":]

    reg.fit(train[predictors], train["target"])
    predictions = reg.predict(test[predictors])

    error = mean_squared_error(test["target"], predictions)

    combined = pd.concat(
        [test["target"], pd.Series(predictions, index=test.index)], axis=1
    )
    combined.columns = ["actual", "predictions"]
    return error, combined

# ── 12. Improved model with rolling features ──────────────────────────────────
predictors = ["precip", "temp_max", "temp_min", "month_day_max", "max_min"]
error, combined = create_predictions(predictors, core_weather, reg)
print(f"\n=== MSE with rolling features: {error:.4f} ===")

combined.plot(title="Actual vs Predicted (Rolling Features)")
plt.tight_layout()
plt.show()

# ── 13. Add expanding monthly & day-of-year averages ─────────────────────────
core_weather["monthly_avg"] = (
    core_weather
    .groupby(core_weather.index.month, group_keys=False)["temp_max"]
    .transform(lambda x: x.expanding(1).mean())
)
core_weather["day_of_year_avg"] = (
    core_weather
    .groupby(core_weather.index.day_of_year, group_keys=False)["temp_max"]
    .transform(lambda x: x.expanding(1).mean())
)

error, combined = create_predictions(
    predictors + ["monthly_avg", "day_of_year_avg"], core_weather, reg
)
print(f"\n=== MSE with all features: {error:.4f} ===")

print("\n=== Final Ridge coefficients ===")
print(dict(zip(predictors + ["monthly_avg", "day_of_year_avg"], reg.coef_)))

# ── 14. Feature correlations with target ──────────────────────────────────────
print("\n=== Correlation with target ===")
print(core_weather.corr(numeric_only=True)["target"])

# ── 15. Worst predictions ─────────────────────────────────────────────────────
combined["diff"] = (combined["actual"] - combined["predictions"]).abs()
print("\n=== Top 10 worst predictions ===")
print(combined.sort_values("diff", ascending=False).head(10))

print("\nWeather prediction script completed successfully!")
