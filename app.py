
import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA

st.set_page_config(page_title="Indian Stock ARIMA Forecast", layout="wide")
st.title("Indian Stock Forecasting (Yahoo Finance + ARIMA)")

default = ["RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS",
           "SBIN.NS","LT.NS","ITC.NS","BHARTIARTL.NS","ASIANPAINT.NS"]

ticker = st.selectbox("Select Stock", default)
custom = st.text_input("Or enter Yahoo ticker (e.g. ADANIENT.NS)")
if custom.strip():
    ticker = custom.strip().upper()

with st.spinner("Downloading 5 years of data..."):
    df = yf.download(ticker, period="5y", auto_adjust=True, progress=False)

if df.empty:
    st.error("No data found.")
    st.stop()

close = df["Close"].dropna()

st.subheader("Historical Data")
st.dataframe(df.tail())

p = st.number_input("p",0,5,5)
d = st.number_input("d",0,2,1)
q = st.number_input("q",0,5,0)

if st.button("Forecast to June 2027"):
    model = ARIMA(close, order=(p,d,q))
    fit = model.fit()

    future_dates = pd.bdate_range(start=close.index[-1]+pd.Timedelta(days=1),
                                  end="2027-06-30")
    steps = len(future_dates)
    forecast = fit.forecast(steps=steps)

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Forecast": forecast.values
    })

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=close.index,y=close.values,name="Historical"))
    fig.add_trace(go.Scatter(x=forecast_df["Date"],y=forecast_df["Forecast"],
                             name="Forecast"))
    st.plotly_chart(fig,use_container_width=True)

    june = forecast_df[forecast_df["Date"].dt.strftime("%Y-%m")=="2027-06"]
    st.subheader("June 2027 Forecast")
    st.dataframe(june)

    csv = june.to_csv(index=False).encode()
    st.download_button("Download June 2027 CSV",csv,"forecast_june_2027.csv","text/csv")
