# Climate Risk and Health Prediction

An end-to-end machine learning classification project predicting whether recorded mortality cases across Uganda are **climate-sensitive** (`is_climate_sensitive`) using demographic records and local meteorological data.

---

## Project Overview

Climate variability—such as high temperatures, wide daily thermal swings, and erratic rainfall—drives vector-borne (e.g., malaria) and waterborne health risks. This project builds and evaluates supervised machine learning models to identify vulnerable populations and high-risk weather conditions to support proactive public health planning.

---

## Dataset Summary

* **Records:** `3,146` mortality records across rural and peri-urban areas in Uganda (including Iganga, Mayuge, Bugweri, Mbale, Kalangala, and Kikuube).
* **Target Variable:** `is_climate_sensitive` (`1` = Climate-sensitive mortality [65.1%], `0` = Non-climate-sensitive mortality [34.9%]).
* **Features:**
  * **Demographic:** `age`, `gender`, `zone` (`Rural` vs. `Peri_urban`)
  * **Meteorological:** `avg_temperature`, `max_temperature`, `min_temperature`, `precipitation`
  * **Temporal & Geographic:** `deathdate`, `latitude`, `longitude`, `location`

---

## Workflow & Methodology

1. **Exploratory Data Analysis (EDA):** Verified zero missing/duplicate records and visualized class balance, age distributions, residential zones, and weather patterns.
2. **Preprocessing:** Applied `StandardScaler` to numerical features and `OneHotEncoder` to categorical features inside a `ColumnTransformer` pipeline to prevent data leakage.
3. **Feature Engineering:** Created domain-specific predictors:
   * `is_under_5` (`age <= 5`) and `is_elderly` (`age >= 65`)
   * `temp_swing` (`max_temperature - min_temperature`)
   * `month`, `season_wet` (Uganda's bimodal rainy seasons: Mar–May & Sep–Nov), and `is_rainy_day` (`precipitation > 1.0 mm`)
4. **Model Benchmarking & Optimization:** Evaluated **Logistic Regression**, **Random Forest**, and **Gradient Boosting** on an 80/20 stratified split, validated with 5-fold cross-validation, and tuned hyperparameters using `GridSearchCV`.

---

## Key Results & Insights

* **Age is the #1 Predictor:** `age` and `is_under_5` account for the largest share of predictive power—infants and children under 5 face substantially higher climate-sensitive mortality risk, whereas older adults face higher risk from non-climate-related causes.
* **Weather & Rural Vulnerability:** Higher average temperatures, rainfall events, and living in **rural** areas increase climate-sensitive mortality risk.
* **Model Performance:**
  * **Logistic Regression (Baseline):** `75.1%` Test Accuracy (`0.82` F1-score on climate-sensitive cases).
  * **Tuned Gradient Boosting (`learning_rate=0.03`, `max_depth=4`, `n_estimators=100`):** `72.5%` Test Accuracy, **`0.803` F1-Score**, and **`0.781` ROC-AUC**.

---

## Repository Structure

```text
├── CLIMATE RISK PROJECT.ipynb                        # Main end-to-end Jupyter Notebook (Phases 1–10)
├── Train (1).csv                                     # Training dataset (3,146 records)
├── Test.csv                                          # Test dataset
├── data_dictionary.csv                               # Primary dataset feature descriptions
├── downloaded_climate_features_data_dictionary.csv   # Supplementary satellite/climate dictionary
├── Project Description.docx                          # Project submission summary
└── README.md                                         # Project documentation
```

---

## Recommendations

1. **Prioritize Under-5 Interventions:** Direct malaria prevention, clean water access, and oral rehydration resources toward children under 5 in rural communities ahead of Uganda's rainy seasons.
2. **Weather-Linked Early Warnings:** Pair local temperature and rainfall forecasts with community health worker outreach during high-risk weather periods.
3. **Future Enhancements:** Incorporate lagged 7-, 30-, and 90-day cumulative rainfall/temperature features, vegetation indices (NDVI), and elevation data to capture delayed environmental health impacts.
