import altair as alt
import joblib
import pandas as pd
import streamlit as st

import drift

# ----------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------
st.set_page_config(page_title="Disaster Severity Predictor", page_icon="🌪️", layout="centered")

MODEL_PATH = "model.pkl"
DATA_PATH = "disaster_events.csv"       # reference (training) data for drift + About tab
LOG_PATH = "prediction_log.csv"         # every prediction made in the app is logged here

NUM_COLS = [
    "affected_population",
    "estimated_economic_loss_usd",
    "infrastructure_damage_index",
]
CAT_COLS = ["disaster_type"]
DISASTER_TYPES = [
    "Drought", "Earthquake", "Flood", "Hurricane",
    "Landslide", "Volcanic Eruption", "Wildfire",
]
MIN_RELIABLE_ROWS = 30
STATUS_ICON = {"Stable": "🟢 Stable", "Warning": "🟠 Warning", "Drift": "🔴 Drift", "No data": "⚪ No data"}


# ----------------------------------------------------------------------
# Load model / data (cached)
# ----------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    try:
        return pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        return None


try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load `{MODEL_PATH}`: {e}")
    st.stop()


def predict(df: pd.DataFrame):
    df = df[NUM_COLS + CAT_COLS]
    pred = model.predict(df)
    proba = model.predict_proba(df)[:, 1]
    return pred, proba


@st.cache_data
def reference_frame():
    """Training data used as the drift baseline (same de-duplication as training)."""
    data = load_data()
    if data is None:
        return None
    return data.drop_duplicates().reset_index(drop=True)


@st.cache_data
def reference_probabilities():
    ref = reference_frame()
    return None if ref is None else predict(ref)[1]


def log_predictions(features: pd.DataFrame, pred, proba, source: str):
    try:
        drift.append_log(LOG_PATH, features[NUM_COLS + CAT_COLS], pred, proba, source)
    except OSError as e:
        st.warning(f"Could not write prediction log: {e}")


def distribution_chart(detail: dict) -> alt.Chart:
    n = len(detail["labels"])
    df = pd.DataFrame({
        "bin": detail["labels"] * 2,
        "dataset": ["Reference"] * n + ["Current"] * n,
        "share": list(detail["ref_props"]) + list(detail["cur_props"]),
    })
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("bin:N", sort=None, title=None, axis=alt.Axis(labelAngle=-35)),
            xOffset="dataset:N",
            y=alt.Y("share:Q", title="Share of rows", axis=alt.Axis(format="%")),
            color=alt.Color("dataset:N", title=None, sort=["Reference", "Current"]),
            tooltip=["bin", "dataset", alt.Tooltip("share:Q", format=".1%")],
        )
        .properties(height=300)
    )


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
st.title("🌪️ Major Disaster Predictor")
st.caption("Predicts whether a disaster event is classified as a **major disaster** "
           "using a tuned Gradient Boosting pipeline.")

tab_single, tab_batch, tab_drift, tab_about = st.tabs(
    ["Single prediction", "Batch (CSV)", "Drift monitoring", "About"]
)

# ---------------------------- Single ----------------------------------
with tab_single:
    st.subheader("Enter event details")

    c1, c2 = st.columns(2)
    with c1:
        disaster_type = st.selectbox("Disaster type", DISASTER_TYPES)
        affected_population = st.number_input(
            "Affected population", min_value=0, max_value=1_000_000,
            value=27_000, step=1_000,
        )
    with c2:
        economic_loss = st.number_input(
            "Estimated economic loss (USD)", min_value=0.0, max_value=1_000_000_000.0,
            value=4_800_000.0, step=100_000.0, format="%.2f",
        )
        damage_index = st.slider(
            "Infrastructure damage index", min_value=0.0, max_value=1.0,
            value=0.55, step=0.01,
        )

    if st.button("Predict", type="primary", width="stretch"):
        row = pd.DataFrame([{
            "affected_population": affected_population,
            "estimated_economic_loss_usd": economic_loss,
            "infrastructure_damage_index": damage_index,
            "disaster_type": disaster_type,
        }])
        pred, proba = predict(row)
        log_predictions(row, pred, proba, "single")
        p = float(proba[0])

        st.divider()
        if int(pred[0]) == 1:
            st.error("### 🚨 Major disaster")
        else:
            st.success("### ✅ Not a major disaster")

        m1, m2 = st.columns(2)
        m1.metric("Probability: major", f"{p:.1%}")
        m2.metric("Probability: not major", f"{1 - p:.1%}")
        st.progress(min(max(p, 0.0), 1.0))

        with st.expander("Input sent to model"):
            st.dataframe(row, width="stretch")

# ---------------------------- Batch -----------------------------------
with tab_batch:
    st.subheader("Upload a CSV for bulk predictions")
    st.write("Required columns: `" + "`, `".join(NUM_COLS + CAT_COLS) + "`")

    template = pd.DataFrame({
        "disaster_type": ["Wildfire", "Flood"],
        "affected_population": [31104, 12000],
        "estimated_economic_loss_usd": [2768213.39, 900000.0],
        "infrastructure_damage_index": [0.59, 0.20],
    })
    st.download_button("Download template CSV", template.to_csv(index=False),
                       file_name="template.csv", mime="text/csv")

    up = st.file_uploader("Choose CSV file", type="csv", key="batch_upload")
    if up is not None:
        df = pd.read_csv(up)
        missing = [c for c in NUM_COLS + CAT_COLS if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            pred, proba = predict(df)
            out = df.copy()
            out["predicted_is_major"] = pred
            out["probability_major"] = proba.round(4)

            # log each uploaded file once (Streamlit reruns the script on every interaction)
            batch_key = (up.name, up.size)
            if st.session_state.get("last_logged_batch") != batch_key:
                log_predictions(df, pred, proba, "batch")
                st.session_state["last_logged_batch"] = batch_key

            a, b, c = st.columns(3)
            a.metric("Rows", len(out))
            b.metric("Predicted major", int(out["predicted_is_major"].sum()))
            c.metric("Avg. probability", f"{out['probability_major'].mean():.1%}")

            st.dataframe(out, width="stretch")
            st.download_button("Download predictions", out.to_csv(index=False),
                               file_name="predictions.csv", mime="text/csv")

# ---------------------------- Drift -----------------------------------
with tab_drift:
    st.subheader("Data drift monitoring")
    st.caption("Compares incoming data against the training data. "
               "Numeric features: PSI + KS test. Categorical: PSI + chi-square. "
               "Prediction drift is checked on the predicted probability.")

    ref = reference_frame()
    if ref is None:
        st.error(f"Reference data `{DATA_PATH}` not found, so drift can't be computed.")
    else:
        with st.expander("Thresholds"):
            t1, t2 = st.columns(2)
            warn_t = t1.number_input("PSI warning ≥", 0.01, 1.0, drift.PSI_WARN, 0.01)
            drift_t = t2.number_input("PSI drift ≥", 0.02, 2.0, drift.PSI_DRIFT, 0.01)
            st.caption("PSI < 0.10 stable · 0.10–0.25 moderate shift · ≥ 0.25 significant drift (common rule of thumb). "
                       "The status uses PSI; the KS / chi-square p-value is shown as supporting evidence "
                       "(with large samples, tiny shifts can look 'significant').")

        source = st.radio("Compare the reference data against",
                          ["Logged predictions", "Uploaded CSV"], horizontal=True)

        cur, cur_proba = None, None

        if source == "Logged predictions":
            log = drift.read_log(LOG_PATH)
            if log.empty:
                st.info("No predictions logged yet. Make predictions in the other tabs "
                        "(single or batch) and they will appear here.")
            else:
                n_log = len(log)
                last_n = st.number_input("Use the most recent N logged rows",
                                         min_value=1, max_value=n_log, value=min(n_log, 500))
                cur = log.tail(int(last_n)).reset_index(drop=True)
                cur_proba = cur["probability_major"] if "probability_major" in cur else None
                st.caption(f"{n_log:,} rows logged · first: {log['timestamp'].iloc[0]} · "
                           f"last: {log['timestamp'].iloc[-1]}")
                with st.expander("Recent log entries"):
                    st.dataframe(log.tail(20).iloc[::-1], width="stretch")
                if st.button("Clear prediction log"):
                    drift.clear_log(LOG_PATH)
                    st.rerun()
        else:
            drift_up = st.file_uploader("Upload current data (CSV)", type="csv", key="drift_upload")
            if drift_up is not None:
                cur = pd.read_csv(drift_up)
                miss = [c for c in NUM_COLS + CAT_COLS if c not in cur.columns]
                if miss:
                    st.error(f"Missing columns: {miss}")
                    cur = None
                else:
                    cur_proba = pd.Series(predict(cur)[1])

        if cur is not None:
            if len(cur) < MIN_RELIABLE_ROWS:
                st.warning(f"Only {len(cur)} rows in the current data. Drift metrics are unreliable "
                           f"below ~{MIN_RELIABLE_ROWS} rows.")

            extra = {}
            ref_proba = reference_probabilities()
            if cur_proba is not None and ref_proba is not None:
                extra["predicted probability"] = (pd.Series(ref_proba), cur_proba)

            summary, details = drift.compute_drift(
                ref, cur, NUM_COLS, CAT_COLS, extra_numeric=extra,
                warn=warn_t, drift=drift_t,
            )

            n_drift = int((summary["Status"] == "Drift").sum())
            n_warn = int((summary["Status"] == "Warning").sum())
            k1, k2, k3 = st.columns(3)
            k1.metric("Rows analysed", f"{len(cur):,}")
            k2.metric("Features drifted", f"{n_drift} / {len(summary)}")
            k3.metric("Warnings", n_warn)

            if n_drift:
                st.error("Significant drift detected. Check the flagged features below and consider retraining.")
            elif n_warn:
                st.warning("Moderate shift detected in some features. Keep an eye on them.")
            else:
                st.success("No meaningful drift detected.")

            shown = summary.copy()
            shown["Status"] = shown["Status"].map(STATUS_ICON)
            st.dataframe(shown, hide_index=True, width="stretch")
            st.download_button("Download drift report (CSV)", summary.to_csv(index=False),
                               file_name="drift_report.csv", mime="text/csv")

            if "predicted_is_major" in cur.columns:
                pred_rate = cur["predicted_is_major"].mean()
            elif cur_proba is not None:
                pred_rate = float((cur_proba >= 0.5).mean())
            else:
                pred_rate = None
            if pred_rate is not None and ref_proba is not None:
                ref_rate = float((ref_proba >= 0.5).mean())
                st.metric("Predicted 'major' rate", f"{pred_rate:.1%}",
                          delta=f"{(pred_rate - ref_rate) * 100:+.1f} pts vs reference ({ref_rate:.1%})",
                          delta_color="off")

            st.divider()
            st.markdown("#### Distribution comparison")
            feat = st.selectbox("Feature", list(details.keys()))
            if feat:
                d = details[feat]
                st.altair_chart(distribution_chart(d), width="stretch")
                info = [f"PSI **{d['psi']:.3f}**",
                        f"{d['test']} p-value **{d['p_value']:.4f}**"]
                if d["kind"] == "numeric":
                    info.append(f"mean {d['ref_mean']:,.3g} → {d['cur_mean']:,.3g}")
                if d["missing_rate"] > 0:
                    info.append(f"missing in current data: {d['missing_rate']:.1%}")
                st.markdown(" · ".join(info))
                if d["unseen"]:
                    st.warning(f"Categories not seen in training: {', '.join(d['unseen'])}")

# ---------------------------- About -----------------------------------
with tab_about:
    st.subheader("Model")
    final = model.named_steps["Model"]
    st.write(f"**Algorithm:** {type(final).__name__}")
    st.write("**Preprocessing:** median imputation + StandardScaler for numerics; "
             "most-frequent imputation + one-hot encoding for `disaster_type`.")
    st.write("**Features used:** " + ", ".join(NUM_COLS + CAT_COLS))
    st.json({k: (round(v, 4) if isinstance(v, float) else v)
             for k, v in final.get_params().items()
             if k in ["n_estimators", "learning_rate", "max_depth",
                      "min_samples_split", "min_samples_leaf", "subsample"]})

    data = load_data()
    if data is not None:
        st.subheader("Dataset snapshot")
        st.write(f"{len(data):,} rows · "
                 f"{data['is_major_disaster'].mean():.1%} labelled major")
        st.dataframe(data.sample(8, random_state=1), width="stretch")
