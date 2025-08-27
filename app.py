
import json
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report

st.set_page_config(page_title="Credit Scoring App", page_icon="📊", layout="wide")

@st.cache_data
def load_csv(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    return df

@st.cache_resource
def train_model(df: pd.DataFrame, target_col: str):
    X = df.drop(columns=[target_col])
    y = df[target_col]

    numeric_features = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_transformer, numeric_features)],
        remainder="drop"
    )

    clf = LogisticRegression(max_iter=200)
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", clf)])

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_val)
    y_proba = pipe.predict_proba(X_val)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "roc_auc": float(roc_auc_score(y_val, y_proba)),
        "confusion_matrix": confusion_matrix(y_val, y_pred).tolist(),
        "classification_report": classification_report(y_val, y_pred, output_dict=True)
    }

    meta = {"features": numeric_features, "target": target_col}
    return pipe, metrics, meta

def risk_bucket(prob: float) -> str:
    if prob < 0.2:
        return "LOW"
    elif prob < 0.5:
        return "MEDIUM"
    elif prob < 0.75:
        return "HIGH"
    else:
        return "VERY HIGH"

st.title("📊 Credit Scoring App — Streamlit Template")
st.caption("Build, evaluate, and use a simple credit scoring model in minutes.")

st.sidebar.header("⚙️ Configuration")
mode = st.sidebar.radio("Choose data source:", ["Use bundled sample_data.csv", "Upload my CSV"], index=0)

target_col = "SeriousDlqin2yrs"
st.sidebar.write("**Target column:**", target_col)

if mode == "Use bundled sample_data.csv":
    df = load_csv("sample_data.csv")
    st.success("Loaded bundled sample_data.csv ✅")
else:
    file = st.sidebar.file_uploader("Upload your CSV", type=["csv"])
    if file is None:
        st.warning("Please upload a CSV to continue.")
        st.stop()
    df = load_csv(file)
    st.success("CSV uploaded successfully ✅")

required_cols = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfDependents",
    target_col
]

missing = [c for c in required_cols if c not in df.columns]
if missing:
    st.error(f"Your dataset is missing required columns: {missing}")
    st.stop()

tab1, tab2, tab3 = st.tabs(["👀 Explore Data", "🧠 Train & Evaluate", "🔮 Predict"])

with tab1:
    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)
    st.markdown("**Shape:** {} rows × {} columns".format(*df.shape))
    st.markdown("**Default rate:** {:.1f}%".format(100 * df[target_col].mean()))
    with st.expander("Show column descriptions"):
        st.markdown(
            "- **RevolvingUtilizationOfUnsecuredLines**: Fraction of available unsecured credit being used\n"
            "- **age**: Borrower age in years\n"
            "- **DebtRatio**: Total monthly debt payments / total monthly income\n"
            "- **MonthlyIncome**: Monthly income (currency-agnostic)\n"
            "- **NumberOfOpenCreditLinesAndLoans**: Count of open lines/loans\n"
            "- **NumberOfTimes90DaysLate**: Historical 90+ days past due occurrences\n"
            "- **NumberRealEstateLoansOrLines**: Mortgage/real-estate lines\n"
            "- **NumberOfDependents**: Household dependents\n"
            "- **SeriousDlqin2yrs**: Target (1=default within 2 years, 0=no default)"
        )

with tab2:
    st.subheader("Model Training & Evaluation")
    with st.spinner("Training model..."):
        pipe, metrics, meta = train_model(df, target_col)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        st.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    with col2:
        st.markdown("**Confusion Matrix** (rows: true, cols: pred)")
        cm_df = pd.DataFrame(metrics["confusion_matrix"], columns=["Pred 0", "Pred 1"], index=["True 0", "True 1"])
        st.dataframe(cm_df, use_container_width=True)

    st.markdown("**Classification Report**")
    st.json(metrics["classification_report"], expanded=False)

    meta_json = json.dumps(meta, indent=2)
    st.download_button("⬇️ Download Model Meta (features list & target)", meta_json, "model_meta.json", "application/json")
    st.info("Tip: For production, persist the trained pipeline with joblib/pickle and load it for inference.")

with tab3:
    st.subheader("Make a Prediction")
    c1, c2, c3 = st.columns(3)
    with c1:
        RevolvingUtilizationOfUnsecuredLines = st.number_input("Revolving Utilization (0-1.5)", 0.0, 1.5, 0.35, 0.01)
        DebtRatio = st.number_input("Debt Ratio (0-5)", 0.0, 5.0, 0.9, 0.01)
        NumberOfOpenCreditLinesAndLoans = st.number_input("Open Credit Lines/Loans", 0, 30, 8, 1)
    with c2:
        age = st.number_input("Age (years)", 18, 100, 40, 1)
        MonthlyIncome = st.number_input("Monthly Income", 0, 10_000_000, 500_000, 10_000)
        NumberOfTimes90DaysLate = st.number_input("Times 90+ Days Late", 0, 20, 0, 1)
    with c3:
        NumberRealEstateLoansOrLines = st.number_input("Real Estate Loans/Lines", 0, 20, 1, 1)
        NumberOfDependents = st.number_input("Dependents", 0, 10, 1, 1)

    if st.button("Predict"):
        X_new = pd.DataFrame([{
            "RevolvingUtilizationOfUnsecuredLines": RevolvingUtilizationOfUnsecuredLines,
            "age": age,
            "DebtRatio": DebtRatio,
            "MonthlyIncome": MonthlyIncome,
            "NumberOfOpenCreditLinesAndLoans": NumberOfOpenCreditLinesAndLoans,
            "NumberOfTimes90DaysLate": NumberOfTimes90DaysLate,
            "NumberRealEstateLoansOrLines": NumberRealEstateLoansOrLines,
            "NumberOfDependents": NumberOfDependents
        }])

        pipe, _, _ = train_model(df, target_col)
        proba = float(pipe.predict_proba(X_new)[:, 1][0])

        def bucket(p):
            if p < 0.2: return "LOW"
            if p < 0.5: return "MEDIUM"
            if p < 0.75: return "HIGH"
            return "VERY HIGH"

        st.success(f"Probability of Default: **{proba:.2%}** → Risk Bucket: **{bucket(proba)}**")
        st.caption("Buckets: LOW < 20%, MEDIUM 20-50%, HIGH 50-75%, VERY HIGH ≥ 75%")

st.markdown("---")
st.caption("© 2025 Chumcred Academy — Educational template. Adapt responsibly for production use.")
