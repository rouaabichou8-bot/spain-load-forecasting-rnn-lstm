# Forecasting Spain's Electricity Consumption: RNN vs LSTM

Deep Learning final project, Nov 2026 - Jan 2027.

## Problem
A power grid cannot easily store electricity, so it must anticipate demand.
We forecast Spain's electricity consumption one week ahead (the daily mean
load of each of the next 7 days), using past consumption, the weather of five
cities and calendar information.

## Research question
Does an LSTM forecast better than a simple RNN, and does the gap grow as the
history window gets longer (24, 72, 168 hours)?

## Objectives
1. Beat the naive baseline (same day last week) on the 2018 test set (MAE, RMSE, MAPE).
2. Compare RNN and LSTM under identical conditions for three window lengths.
3. Measure the gain (or absence of gain) brought by an attention layer.

## Data
Kaggle "Hourly energy demand generation and weather" (ENTSO-E, REE, Open Weather),
2015-2018, CC0 licence. Download energy_dataset.csv and weather_features.csv
and place them in data/raw/.

## Setup
Python 3.12 is required (TensorFlow does not support Python 3.14 yet).

py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
## Demo
Link: to be added.