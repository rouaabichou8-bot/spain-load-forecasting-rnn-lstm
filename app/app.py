from datetime import date, timedelta
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras

APP = Path(__file__).resolve().parent
FIRST_DAY = date(2018, 1, 1)
COLORS = alt.Scale(domain=["Actual", "LSTM forecast", "Calendar baseline"],
                   range=["#E8EEF9", "#FFB000", "#4C8DFF"])

st.set_page_config(page_title="Spain Load Forecast", page_icon="⚡", layout="wide")


@st.cache_resource
def load_model():
    return keras.models.load_model(APP / "model.keras", compile=False)


@st.cache_data
def load_data():
    with np.load(APP / "demo_data.npz") as z:
        return {k: z[k] for k in z.files}


data, model = load_data(), load_model()

with st.sidebar:
    st.header("⚡ Controls")
    start = st.date_input("First forecast day", value=date(2018, 3, 5), min_value=FIRST_DAY,
                          max_value=FIRST_DAY + timedelta(days=len(data["y"]) - 1))
    show_actual = st.toggle("Show actual values", value=True)
    st.divider()
    st.caption("Model: LSTM, 128 units\n\nInput: last 168 hours, no weather\n\nTest year: 2018")

i = (start - FIRST_DAY).days
scaled = model.predict([data["X"][i:i + 1], data["F"][i:i + 1]], verbose=0)[0]
forecast = scaled * float(data["load_std"]) + float(data["load_mean"])
actual, calendar = data["y"][i], data["calendar"][i]
days = pd.date_range(start, periods=7)

st.title("Spain Electricity Load Forecast")
st.caption(f"Seven days ahead · {days[0]:%d %B} to {days[-1]:%d %B %Y}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Average forecast", f"{forecast.mean():,.0f} MW", border=True)
c2.metric("Peak day", f"{days[forecast.argmax()]:%a %d %b}", border=True)
if show_actual:
    lstm_mae = np.abs(forecast - actual).mean()
    cal_mae = np.abs(calendar - actual).mean()
    c3.metric("LSTM error (MAE)", f"{lstm_mae:,.0f} MW", border=True,
              delta=f"{lstm_mae - cal_mae:+,.0f} MW vs calendar", delta_color="inverse")
    c4.metric("Calendar error (MAE)", f"{cal_mae:,.0f} MW", border=True)

holidays = [f"{d:%d %b}" for d, flag in zip(days, data["F"][i, :, 0]) if flag > 0.5]
if holidays:
    st.warning(f"Public holiday: {', '.join(holidays)}. The model is weaker on holidays.")

tab_week, tab_input, tab_results = st.tabs(["📈 Forecast", "🕒 Model input", "🏆 Test results"])

with tab_week:
    table = pd.DataFrame({"LSTM forecast": forecast, "Calendar baseline": calendar},
                         index=[f"{d:%a %d %b}" for d in days])
    if show_actual:
        table.insert(0, "Actual", actual)
    long = table.rename_axis("Day").reset_index().melt("Day", var_name="Series", value_name="MW")
    chart = alt.Chart(long).mark_line(point=True, strokeWidth=3).encode(
        x=alt.X("Day:N", sort=list(table.index), title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("MW:Q", scale=alt.Scale(zero=False), title="Daily average load (MW)"),
        color=alt.Color("Series:N", scale=COLORS, legend=alt.Legend(orient="top", title=None)),
        tooltip=["Day", "Series", alt.Tooltip("MW:Q", format=",.0f")])
    st.altair_chart(chart.properties(height=380), width="stretch")
    st.dataframe(table.style.format("{:,.0f}"), width="stretch")

with tab_input:
    past = pd.DataFrame({"Hour": np.arange(-168, 0), "MW": data["past_load"][i]})
    area = alt.Chart(past).mark_area(color="#FFB000", opacity=0.35,
                                     line={"color": "#FFB000"}).encode(
        x=alt.X("Hour:Q", title="Hours before the forecast"),
        y=alt.Y("MW:Q", title="Load (MW)"))
    st.altair_chart(area.properties(height=380), width="stretch")

with tab_results:
    st.subheader("Test 2018, mean absolute error (lower is better)")
    results = pd.DataFrame({
        "Model": ["LSTM + attention", "LSTM tuned (this demo)", "RNN tuned",
                  "Calendar baseline", "MLP", "Naive (last week)"],
        "MAE": [1753, 1766, 1776, 1887, 2120, 2457]})
    bars = alt.Chart(results).mark_bar(color="#FFB000", cornerRadiusEnd=4).encode(
        x=alt.X("MAE:Q", title="MAE (MW)"), y=alt.Y("Model:N", sort="x", title=None))
    st.altair_chart(bars.properties(height=300), width="stretch")
    st.caption("Neural models: without weather, averaged over 3 seeds. The top three are very close. "
               "This demo runs one seed (42) on historical data: it is not a live forecast.")