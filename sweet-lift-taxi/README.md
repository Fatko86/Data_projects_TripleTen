# Sweet Lift Taxi: Hourly Airport Demand Forecasting

## Project Overview
Sweet Lift Taxi collected historical data on taxi orders at airports to attract more drivers during peak hours. This project builds a time-series regression model to predict the number of taxi orders for the **next hour**, helping optimize driver dispatch and reduce passenger wait times.

### Key Findings & Model Performance
* **Temporal Patterns:** Airport order volume shows strong 24-hour daily seasonality and a steady upward trend across the historical dataset.
* **Feature Engineering Impact:** Extracting calendar features (`hour`, `dayofweek`), autoregressive lags, and rolling-mean window features significantly improved predictive accuracy over naive baselines.
* **Best Model:** Tuned **LightGBM** achieved a test **RMSE of 42.86**, beating the project target threshold (**48.0**) and outperforming the lag-1 baseline (**58.93**) by **27.3%**.

| Model | Test RMSE | Notes |
| :--- | :---: | :--- |
| Lag-1 Baseline | 58.93 | Naive previous-hour benchmark |
| Linear Regression | ~45.80 | Trained on calendar, lag, and rolling-mean features |
| **LightGBM (Tuned)** | **42.86** | **Best generalization and accuracy** |

## Project Files
* **Jupyter Notebook:** `sweet_lift_taxi.ipynb` *(Upload your notebook file into this folder)*
* **Dataset:** `/datasets/taxi.csv` (Hourly resampled airport taxi orders)

## Tech Stack & Requirements
* **Language:** Python 3.9+
* **Libraries:** `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `statsmodels`, `matplotlib`

### How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/Fatko86/Data_projects_TripleTen.git](https://github.com/Fatko86/Data_projects_TripleTen.git)
   cd Data_projects_TripleTen/sweet-lift-taxi
   pip install pandas numpy scikit-learn lightgbm statsmodels matplotlib
