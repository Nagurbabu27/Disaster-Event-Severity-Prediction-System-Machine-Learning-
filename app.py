import joblib
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------
st.set_page_config(page_title="Disaster Severity Predictor", page_icon="🌪️", layout="centered")

MODEL_PATH = "model.pkl"
DATA_PATH = "disaster_events.csv"  # optional: only used for sample rows / ranges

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


# ----------------------------------------------------------------------
# Load model (cached)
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


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
st.title("🌪️ Major Disaster Predictor")
st.caption("Predicts whether a disaster event is classified as a **major disaster** "
           "using a tuned Gradient Boosting pipeline.")

tab_single, tab_batch, tab_about = st.tabs(["Single prediction", "Batch (CSV)", "About"])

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

    up = st.file_uploader("Choose CSV file", type="csv")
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

            a, b, c = st.columns(3)
            a.metric("Rows", len(out))
            b.metric("Predicted major", int(out["predicted_is_major"].sum()))
            c.metric("Avg. probability", f"{out['probability_major'].mean():.1%}")

            st.dataframe(out, width="stretch")
            st.download_button("Download predictions", out.to_csv(index=False),
                               file_name="predictions.csv", mime="text/csv")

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