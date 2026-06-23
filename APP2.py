import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as px
import plotly.express as ex
from statsmodels.tsa.arima.model import ARIMA
import pmdarima as pm
import warnings

warnings.filterwarnings('ignore')

# --- Page Configuration ---
st.set_page_config(page_title="Indian Stocks ARIMA Forecaster", layout="wide")

st.title("📈 Indian Stocks ARIMA Forecasting App (June 2027)")
st.markdown("""
This app fetches the last 5 years of historical data for any selected Indian Stock (NSE) via Yahoo Finance, 
fits an automated **ARIMA model**, and forecasts the stock behavior for **June 2027**.
""")

# --- Sidebar Input ---
st.sidebar.header("Stock Selection Settings")

# Sample list of popular Nifty stocks. Users can type any valid NSE ticker.
ticker_list = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", "BHARTIARTL.NS", "SBI-N.NS", "ITC.NS"]
selected_ticker = st.sidebar.selectbox("Select a Stock Ticker (or type custom .NS ticker):", ticker_list)

# Fallback text input for tickers not in the list
custom_ticker = st.sidebar.text_input("Or enter any other Yahoo Finance NSE Ticker (e.g., TATAMOTORS.NS):")
if custom_ticker:
    selected_ticker = custom_ticker.strip().upper()

# --- Data Fetching ---
@st.cache_data(ttl=3600)
def load_data(ticker):
    end_date = datetime.today().strftime('%Y-%m-%d')
    start_date = (datetime.today() - timedelta(days=5*365)).strftime('%Y-%m-%d')
    data = yf.download(ticker, start=start_date, end=end_date)
    return data

if selected_ticker:
    with st.spinner(f"Fetching 5 years of historical data for {selected_ticker}..."):
        df = load_data(selected_ticker)
    
    if df.empty:
        st.error(f"No data found for ticker '{selected_ticker}'. Please ensure it includes the '.NS' suffix for National Stock Exchange of India.")
    else:
        # Clean multi-index columns if present in newer yfinance versions
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        st.success(f"Successfully loaded data for {selected_ticker}!")
        
        # Resample data to weekly or monthly to ensure ARIMA stability and speed
        df_close = df['Close'].resample('W').last().dropna()
        
        # --- Metrics Calculation ---
        last_price = float(df_close.iloc[-1])
        last_date = df_close.index[-1]
        
        # --- ARIMA Modeling & Forecasting ---
        with st.spinner("Fitting auto-ARIMA parameters and generating June 2027 forecasts..."):
            try:
                # auto_arima automatically searches for the best p, d, q parameters
                auto_model = pm.auto_arima(df_close, seasonal=False, stepwise=True, max_p=3, max_q=3, d=1)
                order = auto_model.order
                
                # Fit the final ARIMA model
                model = ARIMA(df_close, order=order)
                fitted_model = model.fit()
                
                # Determine number of periods to forecast up to June 30, 2027
                target_date = datetime(2027, 6, 30)
                weeks_to_forecast = int(np.ceil((target_date - last_date).days / 7))
                
                # Generate forecast steps
                forecast_res = fitted_model.get_forecast(steps=weeks_to_forecast)
                forecast_index = pd.date_range(start=last_date + timedelta(weeks=1), periods=weeks_to_forecast, freq='W')
                forecast_series = pd.Series(forecast_res.predicted_mean.values, index=forecast_index)
                
                # Filter specifically for June 2027
                june_2027_forecast = forecast_series['2027-06']
                
                if june_2027_forecast.empty:
                    # In case the structural date math falls just short, pull the nearest future window
                    june_2027_forecast = forecast_series.tail(4)
                
                # Expected final forecasted price at the end of June 2027
                forecasted_june_price = float(june_2027_forecast.iloc[-1])
                price_change = forecasted_june_price - last_price
                percentage_change = (price_change / last_price) * 100
                
            except Exception as e:
                st.error(f"Could not compute ARIMA for this specific stock timeline. Error: {e}")
                st.stop()
        
        # --- P&L Highlights ---
        st.subheader("📊 Forecast Summary to June 2027")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Last Historical Price", f"₹{last_price:.2f}", help=f"As of {last_date.strftime('%Y-%m-%d')}")
        col2.metric("Projected June 2027 Price", f"₹{forecasted_june_price:.2f}")
        
        # Color coding metrics logic based on P&L
        if price_change >= 0:
            pnl_color = "green"
            pnl_label = "Expected Profit"
            delta_str = f"+₹{price_change:.2f} (+{percentage_change:.2f}%)"
            st.markdown(f"<div style='padding:15px; border-radius:5px; background-color:#e1f5fe; border-left: 5px solid green;'><h4 style='color:green;margin:0;'>🟢 {pnl_label}: {delta_str}</h4></div>", unsafe_allow_html=True)
        else:
            pnl_color = "red"
            pnl_label = "Expected Loss"
            delta_str = f"-₹{abs(price_change):.2f} ({percentage_change:.2f}%)"
            st.markdown(f"<div style='padding:15px; border-radius:5px; background-color:#ffebee; border-left: 5px solid red;'><h4 style='color:red;margin:0;'>🔴 {pnl_label}: {delta_str}</h4></div>", unsafe_allow_html=True)
            
        col3.metric(label=pnl_label, value=f"₹{price_change:.2f}", delta=f"{percentage_change:.2f}%", delta_color="normal" if price_change >= 0 else "inverse")

        # --- Visualizations Section ---
        st.markdown("---")
        st.subheader(f"📈 Multi-Graph Forecasting Visualizations ({selected_ticker})")
        
        # Combining data frames for visualization steps
        hist_df = pd.DataFrame({'Price': df_close, 'Type': 'Historical'})
        fore_df = pd.DataFrame({'Price': forecast_series, 'Type': 'Forecasted'})
        june_df = pd.DataFrame({'Price': june_2027_forecast, 'Type': 'June 2027 Focus'})
        combined_df = pd.concat([hist_df, fore_df])

        # Graph 1: Comprehensive Interactive Line Graph
        st.write("### 1. Line Graph: Historical Trend & Future Projections")
        fig_line = px.line(combined_df.reset_index(), x='index', y='Price', color='Type',
                           labels={'index': 'Date', 'Price': 'Stock Price (INR)'},
                           title=f"{selected_ticker} Historical vs Forecast Timeline")
        fig_line.update_traces(hovertemplate="<b>Date:</b> %{x}<br><b>Price:</b> ₹%{y:.2f}")
        fig_line.update_layout(hovermode="x unified")
        st.plotly_chart(fig_line, use_container_width=True)

        # Tabs for structural breakdown of Bar & Histogram views
        tab1, tab2 = st.tabs(["June 2027 Target Bar Chart", "Historical/Forecast Variance Histogram"])
        
        with tab1:
            st.write("### 2. Bar Graph: Predicted June 2027 Targets")
            # Create a localized bar chart tracking expected weekly price variations across June 2027
            june_plot_df = june_2027_forecast.reset_index()
            june_plot_df.columns = ['Date', 'Projected Price']
            june_plot_df['Date'] = june_plot_df['Date'].dt.strftime('%Y-%m-%d')
            
            fig_bar = px.bar(june_plot_df, x='Date', y='Projected Price',
                             title=f"June 2027 Projected Price Benchmarks",
                             color='Projected Price',
                             color_continuous_scale=ex.colors.sequential.Greens if price_change >= 0 else ex.colors.sequential.Reds)
            fig_bar.update_traces(hovertemplate="<b>Date:</b> %{x}<br><b>Expected Close:</b> ₹%{y:.2f}")
            st.plotly_chart(fig_bar, use_container_width=True)
            
        with tab2:
            st.write("### 3. Histogram Graph: Distribution of Projected Deviations")
            # Histogram mapping variance movements
            combined_diffs = combined_df['Price'].pct_change().dropna() * 100
            fig_hist = px.histogram(combined_diffs, x='Price', 
                                    labels={'Price': 'Percentage Change (%)'},
                                    title="Distribution Intensity of Price Structural Changes (%)",
                                    color_discrete_sequence=[pnl_color])
            fig_hist.update_traces(hovertemplate="<b>Return Range:</b> %{x}%<br><b>Frequency Count:</b> %{y}")
            st.plotly_chart(fig_hist, use_container_width=True)

        # Raw data frame display setup
        with st.expander("View Data Point Breakdown Table"):
            st.write("#### Raw June 2027 Data Projections")
            st.dataframe(june_2027_forecast.rename("Forecasted Price (INR)"))
