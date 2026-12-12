import joblib
from pathlib import Path

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
DATA_PATH = Path(__file__).parent / "Bangladesh_Electricity_Dataset_2019_2026.csv"

st.set_page_config(
    page_title="Bangladesh Electricity Intelligence",
    page_icon="⚡",
    layout="wide",
)

# -------------------------------------------------------------------
# Data preparation and feature engineering (aligned with the notebook)
# -------------------------------------------------------------------
@st.cache_data(show_spinner="Loading and preparing the electricity dataset...")
def load_and_prepare_data(csv_path: str):
    raw = pd.read_csv(csv_path)
    raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
    raw = raw.dropna(subset=["Date"]).sort_values("Date").set_index("Date")
    raw = raw[~raw.index.duplicated(keep="first")]

    rename = {
        "Max. Demand at eve. peak (Generation end)": "demand",
        "Evening-peak Generation (Generation end)": "gen_eve",
        "Maximum Temperature in Dhaka was": "temp",
        "Gas/LF limitation": "gas_limit",
        "Coal supply Limitation": "coal_limit",
        "Low water level in Kaptai lake": "kaptai",
        "Plants under shut down/ maintenance": "shutdown",
    }
    zones = [
        "Dhaka", "Chattogram", "Rajshahi", "Mymensingh", "Sylhet",
        "Barishal", "Rangpur", "Cumilla", "Khulna",
    ]
    load_cols = [f"{zone}_load" for zone in zones]
    required = list(rename) + ["Holiday_cat"] + load_cols
    missing_cols = [c for c in required if c not in raw.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    full_range = pd.date_range(raw.index.min(), raw.index.max(), freq="D")
    df = raw[required].rename(columns=rename).reindex(full_range)
    df.index.name = "Date"

    # Targets are never imputed. Temperature uses past-only forward fill;
    # bfill is only a fallback for leading missing values at the start.
    df.loc[df["temp"] <= 0, "temp"] = np.nan
    df["temp"] = df["temp"].ffill().bfill()

    # Constraint fields persist until a new observation is available.
    for col in ["gas_limit", "coal_limit", "kaptai", "shutdown"]:
        df[col] = df[col].ffill().fillna(0)

    df["Holiday_cat"] = df["Holiday_cat"].fillna(0).astype(int)
    df["dhaka_demand"] = raw["Dhaka_demand"].reindex(full_range)
    df["dhaka_load"] = raw["Dhaka_load"].reindex(full_range)

    return raw, df, load_cols


def make_features(d):
    f = pd.DataFrame(index=d.index)
    dem = d["demand"].ffill()
    gen = d["gen_eve"].ffill()

    for k in [1, 2, 7, 14]:
        f[f"lag_{k}d"] = dem.shift(k)
    for w in [7, 14, 30]:
        f[f"roll_mean_{w}d"] = dem.shift(1).rolling(w).mean()
        f[f"roll_std_{w}d"] = dem.shift(1).rolling(w).std()

    f["gen_lag_1d"] = gen.shift(1)
    f["gen_lag_7d"] = gen.shift(7)
    f["gen_roll_mean_7d"] = gen.shift(1).rolling(7).mean()

    f["temp"] = d["temp"]
    f["temp_lag_1d"] = d["temp"].shift(1)
    f["temp_roll_mean_7d"] = d["temp"].shift(1).rolling(7).mean()
    f["cdd_28"] = (d["temp"] - 28).clip(lower=0)
    f["cdd_30"] = (d["temp"] - 30).clip(lower=0)

    for col in ["gas_limit", "coal_limit", "kaptai", "shutdown"]:
        f[col] = d[col]
    f["total_constraint_mw"] = d[
        ["gas_limit", "coal_limit", "kaptai", "shutdown"]
    ].sum(axis=1)
    f["total_constraint_lag_1d"] = f["total_constraint_mw"].shift(1)

    f["dow"] = d.index.dayofweek
    f["is_weekend"] = d.index.dayofweek.isin([4, 5]).astype(int)
    f["month"] = d.index.month
    f["month_sin"] = np.sin(2 * np.pi * d.index.month / 12)
    f["month_cos"] = np.cos(2 * np.pi * d.index.month / 12)
    f["doy_sin"] = np.sin(2 * np.pi * d.index.dayofyear / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * d.index.dayofyear / 365.25)
    f["Holiday_cat"] = d["Holiday_cat"]
    return f


def add_target_history(base_features, target_series, prefix):
    out = base_features.copy()
    hist = target_series.ffill()
    for lag in [1, 2, 7, 14]:
        out[f"{prefix}_lag_{lag}d"] = hist.shift(lag)
    for window in [7, 14, 30]:
        out[f"{prefix}_roll_mean_{window}d"] = (
            hist.shift(1).rolling(window).mean()
        )
        out[f"{prefix}_roll_std_{window}d"] = (
            hist.shift(1).rolling(window).std()
        )
    return out


def split_target_data(features, target):
    good = target.notna() & features.notna().all(axis=1)
    X, y = features.loc[good], target.loc[good]
    train = X.index < "2025-01-01"
    val = (X.index >= "2025-01-01") & (X.index < "2026-01-01")
    test = X.index >= "2026-01-01"
    return X, y, train, val, test


def regression_candidates():
    return {
        "Ridge": make_pipeline(RobustScaler(), Ridge(alpha=10)),
        "Random Forest": RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.05, max_depth=2,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=3,
            subsample=0.85, colsample_bytree=0.8,
            objective="reg:squarederror", random_state=RANDOM_STATE,
            n_jobs=-1, verbosity=0,
        ),
    }


def regression_metrics(actual, predicted):
    return {
        "MAE (MW)": mean_absolute_error(actual, predicted),
        "RMSE (MW)": np.sqrt(mean_squared_error(actual, predicted)),
        "R²": r2_score(actual, predicted),
    }


@st.cache_resource(show_spinner="Training models and reproducing the notebook evaluation...")
def train_models(csv_path: str):
    raw, df, load_cols = load_and_prepare_data(csv_path)
    base = make_features(df)

    demand_features = add_target_history(
        base, df["dhaka_demand"], "dhaka_demand"
    )
    load_features = add_target_history(
        base, df["dhaka_load"], "dhaka_load"
    )
    load_features["dhaka_demand_lag_1d"] = (
        df["dhaka_demand"].ffill().shift(1)
    )
    load_features["dhaka_demand_lag_7d"] = (
        df["dhaka_demand"].ffill().shift(7)
    )

    results = {}
    comparison_tables = {}

    for label, features, target in [
        ("demand", demand_features, df["dhaka_demand"]),
        ("load", load_features, df["dhaka_load"]),
    ]:
        X, y, tr, va, te = split_target_data(features, target)
        candidates = regression_candidates()
        rows = []
        fitted = {}

        for name, estimator in candidates.items():
            estimator.fit(X.loc[tr], y.loc[tr])
            fitted[name] = estimator
            pv = estimator.predict(X.loc[va])
            pt = estimator.predict(X.loc[te])
            rows.append({
                "Model": name,
                "Validation MAE (MW)": mean_absolute_error(y.loc[va], pv),
                "Validation RMSE (MW)": np.sqrt(mean_squared_error(y.loc[va], pv)),
                "Test MAE (MW)": mean_absolute_error(y.loc[te], pt),
                "Test RMSE (MW)": np.sqrt(mean_squared_error(y.loc[te], pt)),
                "Test R²": r2_score(y.loc[te], pt),
            })

        table = pd.DataFrame(rows).sort_values("Validation MAE (MW)")
        winner = table.iloc[0]["Model"]
        final_model = clone(candidates[winner]).fit(
            X.loc[tr | va], y.loc[tr | va]
        )
        final_pred = final_model.predict(X.loc[te])

        results[label] = {
            "model": final_model,
            "winner": winner,
            "features": list(X.columns),
            "X_test": X.loc[te],
            "y_test": y.loc[te],
            "prediction": final_pred,
            "X_all": X,
            "y_all": y,
            "train_mask": tr,
            "val_mask": va,
            "test_mask": te,
        }
        comparison_tables[label] = table

    # Binary classifier: recorded positive Dhaka_load means occurrence.
    occ_target = (df["dhaka_load"] > 0).astype("int8")
    X_occ, y_occ, tr_occ, va_occ, te_occ = split_target_data(
        load_features, df["dhaka_load"]
    )
    occ = occ_target.loc[X_occ.index]
    clf_candidates = {
        "Dummy baseline": DummyClassifier(strategy="most_frequent"),
        "Random Forest classifier": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "Gradient Boosting classifier": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=2,
            random_state=RANDOM_STATE,
        ),
    }
    classifier_rows = []
    for name, clf in clf_candidates.items():
        clf.fit(X_occ.loc[tr_occ], occ.loc[tr_occ])
        pred = clf.predict(X_occ.loc[va_occ])
        prob = (
            clf.predict_proba(X_occ.loc[va_occ])[:, 1]
            if hasattr(clf, "predict_proba")
            else np.zeros(len(pred))
        )
        classifier_rows.append({
            "Model": name,
            "Validation precision": precision_score(
                occ.loc[va_occ], pred, zero_division=0
            ),
            "Validation recall": recall_score(
                occ.loc[va_occ], pred, zero_division=0
            ),
            "Validation F1": f1_score(
                occ.loc[va_occ], pred, zero_division=0
            ),
            "Validation ROC-AUC": (
                roc_auc_score(occ.loc[va_occ], prob)
                if occ.loc[va_occ].nunique() > 1 else np.nan
            ),
        })

    classifier_table = pd.DataFrame(classifier_rows).sort_values(
        "Validation F1", ascending=False
    )
    best_classifier_name = classifier_table.iloc[0]["Model"]
    best_classifier = clone(clf_candidates[best_classifier_name]).fit(
        X_occ.loc[tr_occ | va_occ], occ.loc[tr_occ | va_occ]
    )
    classifier_prob = best_classifier.predict_proba(X_occ.loc[te_occ])[:, 1]
    classifier_pred = (classifier_prob >= 0.5).astype(int)

    results["classifier"] = {
        "model": best_classifier,
        "winner": best_classifier_name,
        "X_test": X_occ.loc[te_occ],
        "y_test": occ.loc[te_occ],
        "probability": classifier_prob,
        "prediction": classifier_pred,
        "features": list(X_occ.columns),
        "confusion_matrix": confusion_matrix(
            occ.loc[te_occ], classifier_pred,
        ),
        "test_precision": precision_score(
            occ.loc[te_occ], classifier_pred, zero_division=0
        ),
        "test_recall": recall_score(
            occ.loc[te_occ], classifier_pred, zero_division=0
        ),
        "test_f1": f1_score(
            occ.loc[te_occ], classifier_pred, zero_division=0
        ),
    }

    return {
        "raw": raw,
        "df": df,
        "load_cols": load_cols,
        "base_features": base,
        "demand_features": demand_features,
        "load_features": load_features,
        "demand": results["demand"],
        "load": results["load"],
        "classifier": results["classifier"],
        "demand_table": comparison_tables["demand"],
        "load_table": comparison_tables["load"],
        "classifier_table": classifier_table,
    }

def save_trained_models(bundle):
    """Save the final selected models and their feature information."""

    model_dir = Path(__file__).parent / "saved_models"
    model_dir.mkdir(parents=True, exist_ok=True)

    model_artifacts = {
        "dhaka_demand_model": {
            "model": bundle["demand"]["model"],
            "features": bundle["demand"]["features"],
            "model_name": bundle["demand"]["winner"],
        },
        "dhaka_load_model": {
            "model": bundle["load"]["model"],
            "features": bundle["load"]["features"],
            "model_name": bundle["load"]["winner"],
        },
        "load_shedding_classifier": {
            "model": bundle["classifier"]["model"],
            "features": bundle["classifier"]["features"],
            "model_name": bundle["classifier"]["winner"],
        },
    }

    for filename, artifact in model_artifacts.items():
        joblib.dump(
            artifact,
            model_dir / f"{filename}.joblib"
        )

    print(f"Models saved successfully in: {model_dir}")
# -------------------------------------------------------------------
# UI
# -------------------------------------------------------------------
st.title("⚡ Bangladesh Electricity Intelligence")
st.caption(
    "Dhaka electricity demand and load-shedding analysis using historical "
    "daily records and time-ordered machine-learning evaluation."
)

if not DATA_PATH.exists():
    st.error(
        f"Dataset not found: {DATA_PATH.name}. Put the CSV beside app.py "
        "in the GitHub repository."
    )
    st.stop()

try:
    bundle = train_models(str(DATA_PATH))
    save_trained_models(bundle)
except Exception as exc:
    st.exception(exc)
    st.stop()

df = bundle["df"]
raw = bundle["raw"]
latest_date = raw.index.max()
demand_result = bundle["demand"]
load_result = bundle["load"]
classifier_result = bundle["classifier"]

st.warning(
    f"The dataset ends on **{latest_date:%d %B %Y}**. Forecasts are only for "
    "the next day after the latest available record, not for today's live "
    "electricity system. Update the CSV before using this as a current forecast."
)

tab_forecast, tab_performance, tab_explorer, tab_audit = st.tabs(
    ["Next-day forecast", "Model performance", "Dataset explorer", "Model & data audit"]
)

with tab_forecast:
    st.subheader("Forecast the day after the latest dataset record")
    st.write(
        f"Forecast date: **{(latest_date + pd.Timedelta(days=1)):%A, %d %B %Y}**"
    )
    st.info(
        "Enter estimates that would genuinely be available before the forecast "
        "day. Temperature should be a weather forecast; generation constraints "
        "should be planned/forecast values, not the eventual observed values."
    )

    with st.form("forecast_inputs"):
        c1, c2, c3 = st.columns(3)
        with c1:
            next_temp = st.number_input(
                "Forecast maximum temperature (°C)",
                min_value=0.0, max_value=55.0, value=33.0, step=0.5,
            )
            next_holiday = st.selectbox(
                "Holiday category",
                options=[0, 1, 2, 3],
                format_func=lambda x: {
                    0: "0 — No Holiday",
                    1: "1 — Mixed holiday group",
                    2: "2 — Mixed holiday group",
                    3: "3 — Ramadan",
                }[x],
            )
        with c2:
            gas = st.number_input(
                "Gas/LF limitation", min_value=0.0,
                value=float(df["gas_limit"].iloc[-1]), step=10.0,
            )
            coal = st.number_input(
                "Coal supply limitation", min_value=0.0,
                value=float(df["coal_limit"].iloc[-1]), step=10.0,
            )
        with c3:
            kaptai = st.number_input(
                "Kaptai water limitation", min_value=0.0,
                value=float(df["kaptai"].iloc[-1]), step=1.0,
            )
            shutdown = st.number_input(
                "Plants under shutdown/maintenance",
                min_value=0.0, value=float(df["shutdown"].iloc[-1]), step=10.0,
            )
        submitted = st.form_submit_button(
            "Generate next-day forecast", type="primary"
        )

    if submitted:
        next_date = latest_date + pd.Timedelta(days=1)
        live = df.copy()
        live.loc[next_date] = np.nan
        live.loc[next_date, "temp"] = float(next_temp)
        live.loc[next_date, "Holiday_cat"] = int(next_holiday)
        for col, value in [
            ("gas_limit", gas), ("coal_limit", coal),
            ("kaptai", kaptai), ("shutdown", shutdown),
        ]:
            live.loc[next_date, col] = float(value)

        live_base = make_features(live)
        live_demand = add_target_history(
            live_base, live["dhaka_demand"], "dhaka_demand"
        )
        live_load = add_target_history(
            live_base, live["dhaka_load"], "dhaka_load"
        )
        live_load["dhaka_demand_lag_1d"] = (
            live["dhaka_demand"].ffill().shift(1)
        )
        live_load["dhaka_demand_lag_7d"] = (
            live["dhaka_demand"].ffill().shift(7)
        )

        demand_row = live_demand.reindex(
            columns=demand_result["features"]
        ).loc[[next_date]]
        load_row = live_load.reindex(
            columns=load_result["features"]
        ).loc[[next_date]]

        if demand_row.isna().any(axis=None) or load_row.isna().any(axis=None):
            st.error(
                "Could not construct all forecast features. Check that the "
                "dataset contains sufficient recent historical records."
            )
        else:
            demand_forecast = float(
                demand_result["model"].predict(demand_row)[0]
            )
            load_amount = max(
                0.0, float(load_result["model"].predict(load_row)[0])
            )
            load_probability = float(
                classifier_result["model"].predict_proba(load_row)[0, 1]
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Dhaka demand forecast", f"{demand_forecast:,.1f} MW")
            m2.metric("Load-shedding estimate", f"{load_amount:,.1f} MW")
            m3.metric("Load-shedding probability", f"{load_probability:.1%}")
            if load_probability >= 0.5:
                st.warning(
                    "The classifier crosses its 0.5 alert threshold. "
                    "This is a model alert, not a confirmed outage forecast."
                )
            else:
                st.success(
                    "The classifier is below its 0.5 alert threshold. "
                    "This does not guarantee zero load-shedding."
                )
            st.caption(
                "These are model estimates based on user-supplied next-day "
                "inputs. They are not official BPDB forecasts."
            )

with tab_performance:
    st.subheader("Dhaka demand model comparison")
    st.caption(
        "Validation: 2025. Test: 1 January 2026 through the last available "
        "2026 record. Final selected model is refitted on train + validation."
    )
    st.dataframe(
        bundle["demand_table"].round(2),
        use_container_width=True,
        hide_index=True,
    )
    st.metric("Demand model selected by validation MAE", demand_result["winner"])
    demand_actual = demand_result["y_test"]
    demand_pred = demand_result["prediction"]
    st.write("Final refitted model — 2026 test results")
    m1, m2, m3 = st.columns(3)
    dm = regression_metrics(demand_actual, demand_pred)
    m1.metric("MAE", f"{dm['MAE (MW)']:,.1f} MW")
    m2.metric("RMSE", f"{dm['RMSE (MW)']:,.1f} MW")
    m3.metric("R²", f"{dm['R²']:.3f}")
    demand_plot = pd.DataFrame({
        "Actual": demand_actual,
        "Predicted": demand_pred,
    }, index=demand_actual.index).reset_index(names="Date")
    st.plotly_chart(
        px.line(
            demand_plot, x="Date", y=["Actual", "Predicted"],
            title="Dhaka demand: actual vs final-model prediction",
        ),
        use_container_width=True,
    )

    st.divider()
    st.subheader("Dhaka load-shedding amount model comparison")
    st.dataframe(
        bundle["load_table"].round(2),
        use_container_width=True,
        hide_index=True,
    )
    st.metric("Load amount model selected by validation MAE", load_result["winner"])
    lm = regression_metrics(
        load_result["y_test"],
        np.maximum(0, load_result["prediction"]),
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE", f"{lm['MAE (MW)']:,.1f} MW")
    m2.metric("RMSE", f"{lm['RMSE (MW)']:,.1f} MW")
    m3.metric("R²", f"{lm['R²']:.3f}")

    st.divider()
    st.subheader("Load-shedding occurrence classifier")
    st.dataframe(
        bundle["classifier_table"].round(3),
        use_container_width=True,
        hide_index=True,
    )
    cm = classifier_result["confusion_matrix"]
    st.write("Test confusion matrix — rows are actual class, columns are predicted class.")
    st.dataframe(
        pd.DataFrame(
            cm,
            index=["Actual: no shedding", "Actual: shedding"],
            columns=["Predicted: no shedding", "Predicted: shedding"],
        ),
        use_container_width=True,
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Precision", f"{classifier_result['test_precision']:.3f}")
    c2.metric("Recall", f"{classifier_result['test_recall']:.3f}")
    c3.metric("F1 score", f"{classifier_result['test_f1']:.3f}")

with tab_explorer:
    st.subheader("Historical Dhaka indicators")
    history = raw.copy()
    if "Dhaka_demand" in history and "Dhaka_load" in history:
        c1, c2, c3 = st.columns(3)
        c1.metric("Records", f"{len(history):,}")
        c2.metric("Dhaka demand average", f"{history['Dhaka_demand'].mean():,.1f}")
        c3.metric("Recorded positive load days", f"{(history['Dhaka_load'] > 0).sum():,}")
        chart = history[["Dhaka_demand", "Dhaka_load"]].rename(
            columns={
                "Dhaka_demand": "Dhaka demand",
                "Dhaka_load": "Recorded load-shedding",
            }
        ).reset_index()
        st.plotly_chart(
            px.line(
                chart, x="Date", y=["Dhaka demand", "Recorded load-shedding"],
                title="Historical Dhaka demand and recorded load-shedding",
            ),
            use_container_width=True,
        )
    st.subheader("Recent dataset records")
    st.dataframe(
        raw.tail(30).reset_index(),
        use_container_width=True,
        hide_index=True,
    )

with tab_audit:
    st.subheader("Feature sets used by the models")
    st.write(
        f"Dhaka demand model: **{len(demand_result['features'])} features**"
    )
    st.code(", ".join(demand_result["features"]), language="text")
    st.write(
        f"Dhaka load amount and occurrence models: "
        f"**{len(load_result['features'])} features**"
    )
    st.code(", ".join(load_result["features"]), language="text")

    st.subheader("Important modelling caveats")
    st.markdown(
        """
        - No same-day Dhaka demand, supply, or load-shedding target is used as a
          predictor. Dhaka target history enters through lagged and shifted
          rolling features.
        - The common feature builder does use same-day temperature and
          same-day generation-constraint inputs. These must be forecasts or
          planned values available before the forecast day. Historical measured
          values are not automatically available at forecast time.
        - The notebook interpolated missing temperatures using time
          interpolation, which can use later observations. This app instead
          uses forward fill (and only a leading-value fallback) to avoid
          interpolating from future observations. Therefore, scores can differ
          slightly from the notebook.
        - The dataset contains missing calendar dates. The app reindexes to a
          complete daily calendar before constructing lag features.
        - `Dhaka_load` is treated as the recorded target. It is not recalculated
          as demand minus supply because the dataset documentation reports
          verified mismatches.
        - `Holiday_cat` values 1 and 2 represent mixed holiday groups in the
          supplied documentation. They should not be interpreted as a simple
          ordered scale.
        - The workbook documents the original 2019–2024 data as BPDB-derived
          through an external reference, but does not document the provenance
          of the 2025–2026 extension.
        """
    )
    st.subheader("Chronological evaluation design")
    st.markdown(
        """
        | Partition | Dates | Purpose |
        |---|---|---|
        | Train | Before 1 Jan 2025 | Fit candidate models |
        | Validation | 2025 | Select model |
        | Test | From 1 Jan 2026 | Final out-of-sample evaluation |

        Models are refitted on train + validation before the final test
        evaluation. No random shuffle is used.
        """
    )
    st.subheader("Model artifact status")
    st.info(
        "The GitHub repository did not contain saved `.pkl` model artifacts. "
        "This app trains the models from the CSV when first opened and caches "
        "them for the session. The notebook's printed output tables are not "
        "saved model files."
    )

st.caption(
    "Educational/research prototype. Predictions depend on data quality, "
    "input assumptions, and the historical period represented in the dataset."
)
