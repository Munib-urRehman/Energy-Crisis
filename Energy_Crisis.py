import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Renewable Energy Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 16px 20px;
        border-left: 4px solid #1D9E75;
        margin-bottom: 10px;
    }
    .metric-label { font-size: 13px; color: #666; margin-bottom: 4px; }
    .metric-value { font-size: 26px; font-weight: 600; color: #1a1a1a; }
    .metric-delta { font-size: 13px; color: #1D9E75; }
    .section-header {
        font-size: 18px;
        font-weight: 600;
        color: #1a1a1a;
        margin-bottom: 16px;
        padding-bottom: 8px;
        border-bottom: 1px solid #e0e0e0;
    }
    .warning-box {
        background: #fff8e1;
        border-left: 4px solid #f9a825;
        border-radius: 6px;
        padding: 12px 16px;
        font-size: 13px;
        color: #5d4037;
        margin-bottom: 12px;
    }
    .info-box {
        background: #e8f5e9;
        border-left: 4px solid #1D9E75;
        border-radius: 6px;
        padding: 12px 16px;
        font-size: 13px;
        color: #1b5e20;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ─── Data Loading ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("owid-energy-data.csv")
    df = df.sort_values(["country", "year"]).reset_index(drop=True)

    # Keep only real countries (have iso_code), drop aggregate regions
    df = df[df["iso_code"].notna()].copy()

    FEATURES = ["gdp", "population", "energy_per_capita",
                "fossil_fuel_consumption", "electricity_generation"]
    TARGET = "renewables_share_elec"

    keep = FEATURES + [TARGET, "country", "year"]
    if "fossil_share_elec" in df.columns:
        keep.append("fossil_share_elec")

    df = df[keep].dropna(subset=FEATURES + [TARGET])
    df = df[df[TARGET].between(0, 100)]
    return df, FEATURES, TARGET


@st.cache_resource
def train_model(data_hash):
    df, FEATURES, TARGET = load_data()
    X = df[FEATURES]
    y = df[TARGET]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=200, max_depth=12,
        min_samples_leaf=5, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2  = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    importances = pd.Series(
        model.feature_importances_, index=FEATURES
    ).sort_values(ascending=True)

    return model, scaler, r2, mae, importances


# ─── Prophet Forecasting ──────────────────────────────────────────────────────
def get_prophet_available():
    try:
        from prophet import Prophet
        return True, Prophet
    except ImportError:
        return False, None


def forecast_country(df, country, horizon_years=10, interval_width=0.95):
    prophet_ok, Prophet = get_prophet_available()
    ts = (
        df[df["country"] == country][["year", "renewables_share_elec"]]
        .dropna()
        .rename(columns={"year": "ds", "renewables_share_elec": "y"})
        .assign(ds=lambda x: pd.to_datetime(x["ds"], format="%Y"))
        .sort_values("ds")
        .reset_index(drop=True)
    )

    if len(ts) < 10:
        return None, ts, "not_enough_data"

    if prophet_ok:
        model = Prophet(
            interval_width=interval_width,
            yearly_seasonality=False,
            changepoint_prior_scale=0.3,
            seasonality_mode="additive",
        )
        model.fit(ts)
        future   = model.make_future_dataframe(periods=horizon_years, freq="YE")
        forecast = model.predict(future)
        for col in ["yhat", "yhat_lower", "yhat_upper"]:
            forecast[col] = forecast[col].clip(0, 100)
        return forecast, ts, "prophet"
    else:
        from numpy.polynomial.polynomial import polyfit
        ts["t"] = np.arange(len(ts))
        coefs = polyfit(ts["t"], ts["y"], 1)
        last_year = ts["ds"].dt.year.max()
        future_years = range(last_year + 1, last_year + horizon_years + 1)
        t_future = np.arange(len(ts), len(ts) + horizon_years)
        yhat = np.clip(coefs[0] + coefs[1] * t_future, 0, 100)
        residual_std = (ts["y"] - (coefs[0] + coefs[1] * ts["t"])).std()
        expand = np.linspace(1, 2, horizon_years)
        forecast_future = pd.DataFrame({
            "ds":         pd.to_datetime([str(y) for y in future_years]),
            "yhat":       yhat,
            "yhat_lower": np.clip(yhat - 1.96 * residual_std * expand, 0, 100),
            "yhat_upper": np.clip(yhat + 1.96 * residual_std * expand, 0, 100),
        })
        forecast_hist = pd.DataFrame({
            "ds":         ts["ds"],
            "yhat":       np.clip(coefs[0] + coefs[1] * ts["t"], 0, 100),
            "yhat_lower": np.clip(coefs[0] + coefs[1] * ts["t"] - 1.96 * residual_std, 0, 100),
            "yhat_upper": np.clip(coefs[0] + coefs[1] * ts["t"] + 1.96 * residual_std, 0, 100),
        })
        forecast = pd.concat([forecast_hist, forecast_future], ignore_index=True)
        return forecast, ts, "linear"


def plot_forecast(ts, forecast, country, method):
    fig = go.Figure()
    hist_end  = ts["ds"].max()
    fut_mask  = forecast["ds"] > hist_end
    fut       = forecast[fut_mask]
    hist_fc   = forecast[~fut_mask]

    fig.add_trace(go.Scatter(
        x=pd.concat([fut["ds"], fut["ds"][::-1]]),
        y=pd.concat([fut["yhat_upper"], fut["yhat_lower"][::-1]]),
        fill="toself",
        fillcolor="rgba(29,158,117,0.12)",
        line=dict(color="rgba(0,0,0,0)"),
        name="95% confidence",
        hoverinfo="skip",
    ))

    band_scale = (fut["yhat_upper"] - fut["yhat"]) * 0.6
    fig.add_trace(go.Scatter(
        x=pd.concat([fut["ds"], fut["ds"][::-1]]),
        y=pd.concat([
            (fut["yhat"] + band_scale),
            (fut["yhat"] - band_scale)[::-1]
        ]),
        fill="toself",
        fillcolor="rgba(29,158,117,0.25)",
        line=dict(color="rgba(0,0,0,0)"),
        name="80% confidence",
        hoverinfo="skip",
    ))

    fig.add_trace(go.Scatter(
        x=ts["ds"], y=ts["y"],
        mode="lines+markers",
        name="Historical data",
        line=dict(color="#1D9E75", width=2.5),
        marker=dict(size=5, color="#1D9E75"),
    ))

    fig.add_trace(go.Scatter(
        x=forecast["ds"], y=forecast["yhat"],
        mode="lines",
        name="Forecast (yhat)",
        line=dict(color="#0F6E56", width=2, dash="dot"),
        hovertemplate="%{x|%Y}: <b>%{y:.1f}%</b><extra></extra>",
    ))

    fig.add_vline(
        x=hist_end.timestamp() * 1000,
        line_dash="dash", line_color="#888", line_width=1,
        annotation_text="Forecast start",
        annotation_position="top right",
        annotation_font_size=11,
    )

    model_label = {"prophet": "Prophet", "linear": "Linear extrapolation"}.get(method, method)
    fig.update_layout(
        title=dict(text=f"{country} — renewable share of electricity", font_size=16),
        yaxis_title="Renewables share (%)",
        xaxis_title="Year",
        yaxis=dict(range=[0, 105]),
        legend=dict(
            orientation="h", yanchor="bottom",
            y=1.02, xanchor="right", x=1, font_size=12
        ),
        hovermode="x unified",
        template="plotly_white",
        height=430,
        annotations=[dict(
            x=0.01, y=0.01, xref="paper", yref="paper",
            text=f"Model: {model_label}",
            showarrow=False, font=dict(size=11, color="#888"),
        )],
    )
    return fig


# ─── Load data & train ────────────────────────────────────────────────────────
df, FEATURES, TARGET = load_data()
model, scaler, r2, mae, importances = train_model(hash(len(df)))

all_countries = sorted(df["country"].unique())
forecastable  = (
    df.dropna(subset=["renewables_share_elec"])
      .groupby("country").size()
)
forecastable_countries = sorted(forecastable[forecastable >= 10].index.tolist())


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚡ Renewable Energy")
    st.caption("AI-powered prediction & forecasting dashboard")

    st.divider()
    st.subheader("Prediction settings")

    year_mode = st.radio(
        "Data mode",
        ["Specific year", "10-year average"],
        help="Use a single year's data or average the last 10 years for inputs"
    )

    available_years = sorted(df["year"].unique(), reverse=True)

    if year_mode == "Specific year":
        selected_year = st.selectbox("Year", available_years, index=0)
    else:
        selected_year = None

    input_mode = st.radio(
        "Input source",
        ["Auto-fill from country", "Enter manually"],
    )

    if input_mode == "Auto-fill from country":
        selected_country = st.selectbox(
            "Country", all_countries,
            index=all_countries.index("Pakistan") if "Pakistan" in all_countries else 0,
        )

        if year_mode == "Specific year":
            row = df[
                (df["country"] == selected_country) &
                (df["year"] == selected_year)
            ]
        else:
            max_year = df[df["country"] == selected_country]["year"].max()
            row = df[
                (df["country"] == selected_country) &
                (df["year"].between(max_year - 9, max_year))
            ]
            row = row[FEATURES].mean().to_frame().T if not row.empty else pd.DataFrame()

        if not row.empty and not row[FEATURES].dropna().empty:
            vals    = row[FEATURES].iloc[0]
            gdp_val = float(vals["gdp"])                    if pd.notna(vals["gdp"])                    else 1e12
            pop_val = float(vals["population"])             if pd.notna(vals["population"])             else 5e7
            epc_val = float(vals["energy_per_capita"])      if pd.notna(vals["energy_per_capita"])      else 50.0
            ffc_val = float(vals["fossil_fuel_consumption"]) if pd.notna(vals["fossil_fuel_consumption"]) else 1000.0
            elec_val= float(vals["electricity_generation"]) if pd.notna(vals["electricity_generation"]) else 500.0
            auto_filled = True
        else:
            gdp_val, pop_val, epc_val, ffc_val, elec_val = 1e12, 5e7, 50.0, 1000.0, 500.0
            auto_filled = False

        # Build a unique key suffix so widgets re-render when year/country changes
        key_suffix = f"{selected_country}_{selected_year}"
    else:
        selected_country = None
        auto_filled      = False
        gdp_val, pop_val, epc_val, ffc_val, elec_val = 1e12, 5e7, 50.0, 1000.0, 500.0
        key_suffix = "manual"

    st.divider()
    st.subheader("Custom values" if input_mode == "Enter manually" else "Input values")

    if auto_filled:
        st.markdown('<div class="info-box">✓ Values auto-filled from dataset</div>', unsafe_allow_html=True)
    elif input_mode == "Auto-fill from country":
        st.markdown('<div class="warning-box">⚠️ No data found for this country/year combination. Using defaults.</div>', unsafe_allow_html=True)

    # KEY FIX: include key_suffix so Streamlit re-renders widgets on year/country change
    gdp_input  = st.number_input("GDP (USD)",               value=gdp_val,  format="%.2e", step=1e10,  key=f"gdp_{key_suffix}")
    pop_input  = st.number_input("Population",              value=pop_val,  format="%.2e", step=1e6,   key=f"pop_{key_suffix}")
    epc_input  = st.number_input("Energy per capita (kWh)", value=epc_val,  format="%.1f", step=1.0,   key=f"epc_{key_suffix}")
    ffc_input  = st.number_input("Fossil fuel cons. (TWh)", value=ffc_val,  format="%.1f", step=10.0,  key=f"ffc_{key_suffix}")
    elec_input = st.number_input("Electricity gen. (TWh)",  value=elec_val, format="%.1f", step=10.0,  key=f"elec_{key_suffix}")

    predict_btn = st.button("⚡ Predict renewable share", use_container_width=True, type="primary")

    st.divider()
    st.caption(f"Model R² = {r2:.3f}  |  MAE = {mae:.2f}%")


# ─── Prediction logic ─────────────────────────────────────────────────────────
# Always compute the prediction from current inputs (auto-updates when year/country changes)
input_arr = np.array([[gdp_input, pop_input, epc_input, ffc_input, elec_input]])
input_sc  = scaler.transform(input_arr)
live_pred = float(np.clip(model.predict(input_sc)[0], 0, 100))

# Button click locks it into session state; auto-fill also updates it
if "last_prediction" not in st.session_state:
    st.session_state["last_prediction"] = None

if predict_btn or auto_filled:
    st.session_state["last_prediction"] = live_pred


# ─── Main area ────────────────────────────────────────────────────────────────
st.title("🌿 Renewable Energy Intelligence Dashboard")
st.caption("Predict, forecast and explore renewable energy trends worldwide using real OWID data")

# Model metrics row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model accuracy (R²)", f"{r2:.3f}", help="1.0 = perfect prediction")
c2.metric("Mean absolute error", f"{mae:.2f}%", help="Average prediction error in percentage points")
c3.metric("Training records", f"{len(df):,}")
c4.metric("Countries covered", f"{df['country'].nunique()}")

st.divider()

# Prediction result banner
if st.session_state["last_prediction"] is not None:
    pv     = st.session_state["last_prediction"]
    colour = "#1D9E75" if pv >= 50 else ("#f9a825" if pv >= 25 else "#e53935")
    label  = "High renewable ✓" if pv >= 50 else ("Moderate" if pv >= 25 else "Low renewable")
    st.markdown(f"""
    <div style="background:{colour}18; border-left:5px solid {colour};
                border-radius:10px; padding:18px 24px; margin-bottom:20px;">
        <div style="font-size:13px; color:{colour}; font-weight:600; margin-bottom:4px">{label}</div>
        <div style="font-size:32px; font-weight:700; color:{colour}">{pv:.1f}%</div>
        <div style="font-size:13px; color:#555; margin-top:4px">
            Predicted share of electricity from renewables
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Feature importance",
    "📈 Country trend",
    "🌍 Global rankings",
    "🔮 Forecast 2035",
])


# ── Tab 1: Feature Importance ─────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-header">What drives the prediction?</div>', unsafe_allow_html=True)

    feature_labels = {
        "gdp":                     "GDP",
        "population":              "Population",
        "energy_per_capita":       "Energy per capita",
        "fossil_fuel_consumption": "Fossil fuel consumption",
        "electricity_generation":  "Electricity generation",
    }

    imp_df = importances.reset_index()
    imp_df.columns = ["feature", "importance"]
    imp_df["label"] = imp_df["feature"].map(feature_labels)
    imp_df["pct"]   = (imp_df["importance"] * 100).round(1)

    colors = ["#1D9E75" if v == imp_df["importance"].max() else "#9FE1CB"
              for v in imp_df["importance"]]

    fig_imp = go.Figure(go.Bar(
        x=imp_df["importance"],
        y=imp_df["label"],
        orientation="h",
        marker_color=colors,
        text=[f"{p}%" for p in imp_df["pct"]],
        textposition="outside",
        hovertemplate="%{y}: <b>%{x:.4f}</b><extra></extra>",
    ))
    fig_imp.update_layout(
        xaxis_title="Importance score",
        yaxis_title="",
        template="plotly_white",
        height=320,
        margin=dict(l=0, r=60, t=20, b=40),
        showlegend=False,
    )
    st.plotly_chart(fig_imp, use_container_width=True)
    top_feature = imp_df.loc[imp_df["importance"].idxmax(), "label"]
    st.caption(f"The most influential feature is **{top_feature}**. "
               f"This tells you which inputs your Random Forest relies on most when making predictions.")


# ── Tab 2: Country Trend ──────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-header">Historical renewable share for a country</div>', unsafe_allow_html=True)

    # Default to sidebar country if auto-fill mode is active
    default_trend = selected_country if selected_country and selected_country in all_countries else (
        all_countries[all_countries.index("Pakistan")] if "Pakistan" in all_countries else all_countries[0]
    )

    trend_country = st.selectbox(
        "Select country",
        all_countries,
        index=all_countries.index(default_trend),
        key="trend_country",
    )
    cdata = df[df["country"] == trend_country].sort_values("year")

    if cdata["renewables_share_elec"].notna().sum() < 2:
        st.warning("Not enough data to plot a trend for this country.")
    else:
        fig_trend = go.Figure()

        # Full historical line
        fig_trend.add_trace(go.Scatter(
            x=cdata["year"], y=cdata["renewables_share_elec"],
            mode="lines+markers",
            name="Renewables share",
            line=dict(color="#1D9E75", width=2.5),
            marker=dict(size=5),
            hovertemplate="Year %{x}: <b>%{y:.1f}%</b><extra></extra>",
        ))

        if "fossil_share_elec" in cdata.columns and cdata["fossil_share_elec"].notna().sum() > 2:
            fig_trend.add_trace(go.Scatter(
                x=cdata["year"], y=cdata["fossil_share_elec"],
                mode="lines",
                name="Fossil share",
                line=dict(color="#E24B4A", width=1.5, dash="dot"),
                hovertemplate="Year %{x}: <b>%{y:.1f}%</b><extra></extra>",
            ))

        # KEY FIX: highlight the selected year if in "Specific year" mode
        if year_mode == "Specific year" and selected_year is not None:
            highlight = cdata[cdata["year"] == selected_year].dropna(subset=["renewables_share_elec"])
            if not highlight.empty:
                fig_trend.add_trace(go.Scatter(
                    x=highlight["year"],
                    y=highlight["renewables_share_elec"],
                    mode="markers",
                    name=f"Selected year ({selected_year})",
                    marker=dict(size=12, color="#f9a825", symbol="star",
                                line=dict(color="#000", width=1)),
                    hovertemplate=f"Year {selected_year}: <b>%{{y:.1f}}%</b><extra></extra>",
                ))

        fig_trend.update_layout(
            yaxis_title="Share of electricity (%)",
            xaxis_title="Year",
            yaxis=dict(range=[0, 105]),
            template="plotly_white",
            height=380,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified",
        )
        st.plotly_chart(fig_trend, use_container_width=True)

        latest = cdata.dropna(subset=["renewables_share_elec"]).iloc[-1]
        oldest = cdata.dropna(subset=["renewables_share_elec"]).iloc[0]

        # Show selected-year stat if applicable
        if year_mode == "Specific year" and selected_year is not None:
            sel_row = cdata[cdata["year"] == selected_year].dropna(subset=["renewables_share_elec"])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Latest share",      f"{latest['renewables_share_elec']:.1f}%", delta=f"Year {int(latest['year'])}")
            m2.metric("Earliest recorded", f"{oldest['renewables_share_elec']:.1f}%", delta=f"Year {int(oldest['year'])}")
            change = latest["renewables_share_elec"] - oldest["renewables_share_elec"]
            m3.metric("Total change", f"{change:+.1f}%", delta="increase" if change > 0 else "decrease")
            if not sel_row.empty:
                m4.metric(f"Share in {selected_year}",
                          f"{sel_row.iloc[0]['renewables_share_elec']:.1f}%",
                          delta="Selected year")
            else:
                m4.metric(f"Share in {selected_year}", "N/A", delta="No data")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Latest share",      f"{latest['renewables_share_elec']:.1f}%", delta=f"Year {int(latest['year'])}")
            m2.metric("Earliest recorded", f"{oldest['renewables_share_elec']:.1f}%", delta=f"Year {int(oldest['year'])}")
            change = latest["renewables_share_elec"] - oldest["renewables_share_elec"]
            m3.metric("Total change", f"{change:+.1f}%", delta="increase" if change > 0 else "decrease")


# ── Tab 3: Global Rankings ────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-header">Top & bottom countries by renewable share</div>', unsafe_allow_html=True)

    # KEY FIX: default slider to the sidebar selected year so they stay in sync
    default_rank_year = selected_year if selected_year is not None else int(df["year"].max())
    # Clamp to valid range
    default_rank_year = int(np.clip(default_rank_year, df["year"].min(), df["year"].max()))

    rank_year = st.slider(
        "Select year for rankings",
        min_value=int(df["year"].min()),
        max_value=int(df["year"].max()),
        value=default_rank_year,
        key="rank_year",
    )

    rank_df = (
        df[df["year"] == rank_year]
        .dropna(subset=["renewables_share_elec"])
        .sort_values("renewables_share_elec", ascending=False)
    )

    if rank_df.empty:
        st.warning(f"No data available for {rank_year}.")
    else:
        col_top, col_bot = st.columns(2)

        with col_top:
            st.caption(f"🏆 Top 10 — {rank_year}")
            top10 = rank_df.head(10)
            fig_top = go.Figure(go.Bar(
                x=top10["renewables_share_elec"],
                y=top10["country"],
                orientation="h",
                marker_color="#1D9E75",
                text=[f"{v:.1f}%" for v in top10["renewables_share_elec"]],
                textposition="outside",
                hovertemplate="%{y}: <b>%{x:.1f}%</b><extra></extra>",
            ))
            fig_top.update_layout(
                xaxis=dict(range=[0, 115]),
                template="plotly_white",
                height=340,
                margin=dict(l=0, r=50, t=10, b=30),
                showlegend=False,
            )
            st.plotly_chart(fig_top, use_container_width=True)

        with col_bot:
            st.caption(f"⚠️ Bottom 10 — {rank_year}")
            bot10 = rank_df.tail(10).sort_values("renewables_share_elec")
            fig_bot = go.Figure(go.Bar(
                x=bot10["renewables_share_elec"],
                y=bot10["country"],
                orientation="h",
                marker_color="#E24B4A",
                text=[f"{v:.1f}%" for v in bot10["renewables_share_elec"]],
                textposition="outside",
                hovertemplate="%{y}: <b>%{x:.1f}%</b><extra></extra>",
            ))
            fig_bot.update_layout(
                xaxis=dict(range=[0, 115]),
                template="plotly_white",
                height=340,
                margin=dict(l=0, r=50, t=10, b=30),
                showlegend=False,
            )
            st.plotly_chart(fig_bot, use_container_width=True)

        # Show selected country's rank if applicable
        if selected_country and selected_country in rank_df["country"].values:
            country_rank = rank_df.reset_index(drop=True)
            country_rank.index += 1
            c_row = country_rank[country_rank["country"] == selected_country]
            if not c_row.empty:
                rank_pos  = c_row.index[0]
                total     = len(country_rank)
                share_val = c_row.iloc[0]["renewables_share_elec"]
                st.info(
                    f"**{selected_country}** ranks **#{rank_pos} of {total}** countries "
                    f"with a renewable share of **{share_val:.1f}%** in {rank_year}."
                )


# ── Tab 4: Forecast 2035 ──────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-header">Energy mix forecast with confidence bands</div>', unsafe_allow_html=True)

    prophet_available, _ = get_prophet_available()
    if not prophet_available:
        st.markdown("""
        <div class="warning-box">
        <b>Prophet not installed.</b> Using linear extrapolation as fallback.<br>
        For best results run: <code>pip install prophet</code>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="info-box">Using Facebook Prophet — additive trend model with 95% confidence bands.</div>',
                    unsafe_allow_html=True)

    fc_col1, fc_col2, fc_col3 = st.columns([3, 1, 1])
    with fc_col1:
        default_fc = selected_country if selected_country and selected_country in forecastable_countries else (
            "Pakistan" if "Pakistan" in forecastable_countries else forecastable_countries[0]
        )
        fc_country = st.selectbox(
            "Country to forecast",
            forecastable_countries,
            index=forecastable_countries.index(default_fc),
            key="fc_country",
        )
    with fc_col2:
        horizon = st.slider("Horizon (years)", 5, 20, 10, key="fc_horizon")
    with fc_col3:
        interval = st.select_slider(
            "Confidence level",
            options=[0.80, 0.90, 0.95],
            value=0.95,
            format_func=lambda x: f"{int(x*100)}%",
            key="fc_interval",
        )

    with st.spinner(f"Training model for {fc_country}..."):
        forecast, ts, method = forecast_country(df, fc_country, horizon, interval)

    if forecast is None:
        st.warning(f"Not enough data for {fc_country}. Need at least 10 years of recorded renewable share data.")
    else:
        fig_fc = plot_forecast(ts, forecast, fc_country, method)
        st.plotly_chart(fig_fc, use_container_width=True)

        hist_end       = ts["ds"].max()
        last_actual    = ts["y"].iloc[-1]
        fut_forecast   = forecast[forecast["ds"] > hist_end]
        last_fc_row    = fut_forecast.iloc[-1]
        forecast_val   = last_fc_row["yhat"]
        forecast_upper = last_fc_row["yhat_upper"]
        forecast_lower = last_fc_row["yhat_lower"]
        change         = forecast_val - last_actual
        horizon_year   = int(hist_end.year) + horizon

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Current share",        f"{last_actual:.1f}%",    delta=f"{int(hist_end.year)}")
        m2.metric(f"Forecast {horizon_year}", f"{forecast_val:.1f}%", delta=f"{change:+.1f}pp")
        m3.metric("Upper bound",          f"{forecast_upper:.1f}%", delta=f"{interval*100:.0f}% confidence")
        m4.metric("Lower bound",          f"{forecast_lower:.1f}%", delta=f"±{(forecast_upper - forecast_lower)/2:.1f}pp range")

        with st.expander("View forecast data table"):
            fut_table = fut_forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
            fut_table["ds"] = fut_table["ds"].dt.year
            fut_table.columns = ["Year", "Forecast (%)", "Lower bound (%)", "Upper bound (%)"]
            fut_table = fut_table.round(2)
            st.dataframe(fut_table.set_index("Year"), use_container_width=True)

        direction = "increase" if change > 0 else "decrease"
        pace      = "rapid" if abs(change) > 20 else ("steady" if abs(change) > 5 else "slow")
        st.caption(
            f"The model projects a {pace} {direction} of {abs(change):.1f} percentage points "
            f"for {fc_country} over the next {horizon} years, reaching {forecast_val:.1f}% by {horizon_year}. "
            f"The shaded region shows the {int(interval*100)}% confidence interval — wider bands mean higher uncertainty."
        )