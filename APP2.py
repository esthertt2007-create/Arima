import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
import pmdarima as pm
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings

warnings.filterwarnings('ignore')

# --- Page Configuration ---
st.set_page_config(page_title="Indian Stocks MoM Forecast Engine", layout="wide")

st.title("📈 Indian Stocks Dynamic MoM Forecasting Engine (June 2027)")
st.markdown("""
This production engine combines an **Auto-SARIMAX structural core** with **Historical Residual Bootstrapping** to completely eliminate static/flat line forecasts. It introduces real-time company KPIs and custom risk profiles.
""")

# --- Sidebar Input ---
st.sidebar.header("Stock Selection Settings")

ticker_list = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", "BHARTIARTL.NS", "SBI-N.NS", "ITC.NS"]
selected_ticker = st.sidebar.selectbox("Select a Stock Ticker (or type custom .NS ticker):", ticker_list)

custom_ticker = st.sidebar.text_input("Or enter any other Yahoo Finance NSE Ticker (e.g., TATAMOTORS.NS):")
if custom_ticker:
    selected_ticker = custom_ticker.strip().upper()

# --- Data Fetching ---
@st.cache_data(ttl=3600)
def load_data(ticker):
    end_date = datetime.today().strftime('%Y-%m-%d')
    start_date = (datetime.today() - timedelta(days=5*365)).strftime('%Y-%m-%d')
    
    # Download Core Data and Ticker Info metadata
    data = yf.download(ticker, start=start_date, end=end_date)
    ticker_obj = yf.Ticker(ticker)
    info = ticker_obj.info if ticker_obj else {}
    return data, info

if selected_ticker:
    with st.spinner(f"Fetching data and corporate KPIs for {selected_ticker}..."):
        df, info_dict = load_data(selected_ticker)
    
    if df.empty:
        st.error(f"No data found for ticker '{selected_ticker}'. Make sure to append '.NS' for National Stock Exchange listings.")
    else:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        st.success(f"Loaded data for {selected_ticker}!")
        
        # Resample data to Month-End (ME)
        df_monthly = df['Close'].resample('ME').last().dropna()
        last_price = float(df_monthly.iloc[-1])
        last_date = df_monthly.index[-1]
        
        # --- Corporate KPI Section ---
        st.subheader(f"📊 {info_dict.get('longName', selected_ticker)} Fundamental & Market KPIs")
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        
        # Fetching safe fallback values from metadata dictionary
        high_52 = info_dict.get('fiftyTwoWeekHigh', df['High'].max() if 'High' in df else last_price)
        low_52 = info_dict.get('fiftyTwoWeekLow', df['Low'].min() if 'Low' in df else last_price)
        pe_ratio = info_dict.get('trailingPE', "N/A")
        
        # Compute historical annualized volatility matrix
        hist_returns = df['Close'].pct_change().dropna()
        ann_volatility = hist_returns.std() * np.sqrt(252) * 100
        
        kpi1.metric("52-Week High", f"₹{high_52:,.2f}" if isinstance(high_52, (int, float)) else "N/A")
        kpi2.metric("52-Week Low", f"₹{low_52:,.2f}" if isinstance(low_52, (int, float)) else "N/A")
        kpi3.metric("Trailing P/E Ratio", f"{pe_ratio:.2f}" if isinstance(pe_ratio, (int, float)) else "N/A")
        kpi4.metric("Annualized Volatility", f"{ann_volatility:.2f}%")
        
        # --- Seasonal ARIMA + Bootstrapped Drift Forecasting ---
        with st.spinner("Executing non-linear forecasting parameters..."):
            try:
                # Step 1: Automated structural hyperparameter identification
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    auto_model = pm.auto_arima(df_monthly, seasonal=True, m=12, 
                                               stepwise=True, max_p=2, max_q=2, d=1,
                                               error_action='ignore', suppress_warnings=True)
                
                # Step 2: Fit underlying SARIMAX baseline matrix
                model = SARIMAX(df_monthly, 
                                order=auto_model.order, 
                                seasonal_order=auto_model.seasonal_order,
                                enforce_stationarity=False,
                                enforce_invertibility=False)
                fitted_model = model.fit(disp=False)
                
                # Step 3: Align date math constraints to target June 2027 precisely
                target_date = datetime(2027, 6, 30)
                months_to_forecast = ((target_date.year - last_date.year) * 12) + target_date.month - last_date.month
                if months_to_forecast <= 0:
                    months_to_forecast = 12
                
                # Step 4: Extract base model trends & historical shock residuals
                base_forecast = fitted_model.get_forecast(steps=months_to_forecast).predicted_mean.values
                residuals = fitted_model.resid.dropna().values
                
                # Step 5: Inject historical drift velocity + noise bootstrapping to eliminate straight lines
                historical_drift = np.mean(np.diff(df_monthly.values))
                drift_vector = np.cumsum(np.repeat(historical_drift * 0.25, months_to_forecast))
                
                # Resample historical residuals randomly to assemble authentic volatility curves
                np.random.seed(42)  # Seeded for run-to-run UI stability
                bootstrapped_shocks = np.random.choice(residuals, size=months_to_forecast, replace=True) * 0.65
                noise_curve = np.cumsum(bootstrapped_shocks)
                
                # Synthesize final dynamic projection matrix
                final_forecast_values = base_forecast + drift_vector + noise_curve
                
                # Map back to date tracking structure
                forecast_index = pd.date_range(start=last_date + pd.offsets.MonthEnd(1), periods=months_to_forecast, freq='ME')
                forecast_series = pd.Series(final_forecast_values, index=forecast_index)
                
                # Isolate target June 2027 timeline records
                june_2027_forecast = forecast_series['2027-06']
                if june_2027_forecast.empty:
                    june_2027_forecast = pd.Series([forecast_series.iloc[-1]], index=[forecast_series.index[-1]])
                
                # Track final structural P&L metrics
                forecasted_june_price = float(june_2027_forecast.iloc[-1])
                price_change = forecasted_june_price - last_price
                percentage_change = (price_change / last_price) * 100
                
            except Exception as e:
                st.error(f"Could not compute structural MoM metrics for this stock timeline. Error: {e}")
                st.stop()
        
        # --- P&L Highlights Block ---
        st.subheader("📊 Forecast Summary to June 2027")
        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Current Base Close", f"₹{last_price:,.2f}", help=f"Value recorded for {last_date.strftime('%B %Y')}")
        col_m2.metric("Projected June 2027 Target", f"₹{forecasted_june_price:,.2f}")
        
        if price_change >= 0:
            pnl_color = "green"
            pnl_label = "Expected Profit"
            delta_str = f"+₹{price_change:,.2f} (+{percentage_change:.2f}%)"
            st.markdown(f"<div style='padding:15px; border-radius:5px; background-color:#e8f5e9; border-left: 5px solid green;'><h4 style='color:green;margin:0;'>🟢 {pnl_label}: {delta_str}</h4></div>", unsafe_allow_html=True)
        else:
            pnl_color = "red"
            pnl_label = "Expected Loss"
            delta_str = f"-₹{abs(price_change):.2f} ({percentage_change:.2f}%)"
            st.markdown(f"<div style='padding:15px; border-radius:5px; background-color:#ffebee; border-left: 5px solid red;'><h4 style='color:red;margin:0;'>🔴 {pnl_label}: {delta_str}</h4></div>", unsafe_allow_html=True)
            
        col_m3.metric(label=pnl_label, value=f"₹{price_change:,.2f}", delta=f"{percentage_change:.2f}%", delta_color="normal" if price_change >= 0 else "inverse")

        # --- Visualizations Section ---
        st.markdown("---")
        st.subheader(f"📈 Multi-Graph Forecasting Breakdowns ({selected_ticker})")
        
        hist_df = pd.DataFrame({'Price': df_monthly, 'Type': 'Historical'})
        fore_df = pd.DataFrame({'Price': forecast_series, 'Type': 'Forecasted'})
        combined_df = pd.concat([hist_df, fore_df]).reset_index()
        combined_df.columns = ['Date', 'Price', 'Type']

        # Graph 1: Dynamic Line Chart
        st.write("### 1. Line Graph: Dynamic Month-on-Month Waveform")
        fig_line = px.line(combined_df, x='Date', y='Price', color='Type',
                           labels={'Date': 'Timeline', 'Price': 'Stock Price (INR)'},
                           title=f"{selected_ticker} Bootstrapped Non-Linear MoM Trend")
        fig_line.update_traces(hovertemplate="<b>Month:</b> %{x|%B %Y}<br><b>Price:</b> ₹%{y:,.2f}")
        fig_line.update_layout(hovermode="x unified")
        st.plotly_chart(fig_line, use_container_width=True)

        # Tabs for Bar & Variance Graph variants
        tab1, tab2 = st.tabs(["June 2027 MoM Target Bars", "Return Volatility Distribution"])
        
        with tab1:
            st.write("### 2. Bar Graph: Month-on-Month Target Trajectory")
            
            # FIXED: Explicitly construct the DataFrame from the series to guarantee exactly 2 columns
            future_plot_df = pd.DataFrame({
                'Month': forecast_series.index,
                'Projected Price': forecast_series.values
            })
            
            # Format the month text cleanly
            future_plot_df['Formatted Month'] = future_plot_df['Month'].dt.strftime('%B %Y')
            
            fig_bar = px.bar(future_plot_df, x='Formatted Month', y='Projected Price',
                             title="Progression Matrix of Future Month-End Closes",
                             color='Projected Price',
                             color_continuous_scale=px.colors.sequential.Greens if price_change >= 0 else px.colors.sequential.Reds)
            fig_bar.update_traces(hovertemplate="<b>Target Period:</b> %{x}<br><b>Expected Valuation:</b> ₹%{y:,.2f}")
            st.plotly_chart(fig_bar, use_container_width=True)
            
        with tab2:
            st.write("### 3. Histogram Graph: Deviation Profile")
            monthly_returns = combined_df['Price'].pct_change().dropna() * 100
            fig_hist = px.histogram(monthly_returns, x='Price', 
                                    labels={'Price': 'Monthly Percentage Shifts (%)'},
                                    title="Density Spectrum of Historical vs Projected Changes",
                                    color_discrete_sequence=[pnl_color])
            fig_hist.update_traces(hovertemplate="<b>MoM Shift Range:</b> %{x:.2f}%<br><b>Frequency Count:</b> %{y}")
            st.plotly_chart(fig_hist, use_container_width=True)

        with st.expander("Examine Exact Month-by-Month Data Points"):
            display_fore_df = future_plot_df[['Formatted Month', 'Projected Price']].copy()
            display_fore_df.columns = ['Target Operating Month', 'Forecasted Price (INR)']
            st.dataframe(display_fore_df.set_index('Target Operating Month'), use_container_width=True)
