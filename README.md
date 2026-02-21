# Household Power Consumption Forecasting with LSTM

Time series forecasting of household electricity consumption using an LSTM neural network.
The model learns from historical hourly power consumption data and predicts future usage.

## Dataset

**UCI Individual Household Electric Power Consumption**  
Source: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

- ~2 million minute-level measurements (Dec 2006 – Nov 2010)
- Target variable: `Global_active_power` (kilowatts)
- Download the file as `household_power_consumption.txt` and place it in the project root before running.

## Project Structure

```
household-power-consumption-lstm/
│
├── 1_load_and_clean.py       # Load raw data, resample to hourly, save df_hourly.csv
├── 2_data_preparation.py     # Normalize, create sliding windows, train/test split
├── 3_lstm_train.py           # Define, compile and train the LSTM model
├── 4_lstm_test.py            # Evaluate model: MAE, RMSE, actual vs predicted plot
├── 5_forecast_future.py      # Generate 24-hour ahead forecast
│
├── requirements.txt
└── README.md
```

## Workflow

Run the scripts in order:

```bash
python 1_load_and_clean.py
python 2_data_preparation.py
python 3_lstm_train.py
python 4_lstm_test.py
python 5_forecast_future.py
```

Each script produces intermediate files (`.npy`, `.csv`, `.h5`, `.save`) consumed by the next step.

## Model

| Parameter      | Value          |
|----------------|----------------|
| Architecture   | LSTM → Dense(1)|
| LSTM units     | 64             |
| Activation     | tanh           |
| Optimizer      | Adam           |
| Loss           | MSE            |
| Window size    | 24 hours       |
| Train/Test     | 80% / 20%      |
| Early stopping | patience = 5   |

## Requirements

```bash
pip install -r requirements.txt
```

Python 3.9+ recommended.

## Results

After training, `4_lstm_test.py` reports **MAE** and **RMSE** on the held-out test set and plots the
first 200 predictions against the ground truth.  
`5_forecast_future.py` produces a 24-hour forward forecast compared with the actual next-day values.
