import os
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from imblearn.combine import SMOTETomek
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC


@st.cache_data
def load_data(csv_path: str = "lung_cancer.csv") -> pd.DataFrame:
    if not os.path.exists(csv_path):
        st.error(
            f"Dataset file `{csv_path}` not found. "
            f"Please make sure it exists in the same folder as this app."
        )
        st.stop()

    data = pd.read_csv(csv_path)
    return data


def _get_column_name(df: pd.DataFrame, candidates) -> str:
    """
    Try to find a column in df that matches any of the candidate names,
    ignoring case and extra spaces. If not found, raise a clear Streamlit error.
    """
    normalized_cols = {c.strip().upper(): c for c in df.columns}
    for cand in candidates:
        key = cand.strip().upper()
        if key in normalized_cols:
            return normalized_cols[key]

    st.error(
        "Expected one of the following columns, but none were found in your dataset: "
        f"{candidates}\n\n"
        f"Available columns: {list(df.columns)}"
    )
    st.stop()


def preprocess_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, LabelEncoder]:
    data = df.copy()

    # Drop exact duplicates
    data = data.drop_duplicates()

    # Resolve actual column names from the loaded dataset
    target_col = _get_column_name(
        data,
        ["LUNG_CANCER", "LUNG CANCER", "lung_cancer"],
    )
    gender_col = _get_column_name(
        data,
        ["GENDER", "Gender", "gender"],
    )

    # Encode target and gender
    target_encoder = LabelEncoder()
    data[target_col] = target_encoder.fit_transform(data[target_col])

    gender_encoder = LabelEncoder()
    data[gender_col] = gender_encoder.fit_transform(data[gender_col])

    X = data.drop(target_col, axis=1)
    y = data[target_col]
    return X, y, target_encoder


@st.cache_resource
def train_model(random_state: int = 44):
    raw_data = load_data()
    X, y, target_encoder = preprocess_data(raw_data)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    smote_tomek = SMOTETomek(random_state=42)
    X_train_res, y_train_res = smote_tomek.fit_resample(X_train, y_train)

    # Best params from the original GridSearch in the notebook
    model = SVC(C=10, gamma=0.001, probability=True, random_state=random_state)
    model.fit(X_train_res, y_train_res)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics_dict = {
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True
        ),
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "X_test": X_test,
    }

    return model, metrics_dict, raw_data, target_encoder


def set_page_config():
    st.set_page_config(
        page_title="Lung Cancer Risk Prediction",
        page_icon="🫁",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Palette: modern bluish / purple gradient
    primary_color = "#6366F1"  # Indigo
    accent_color = "#EC4899"  # Pink
    secondary_color = "#0EA5E9"  # Sky blue
    glow_color = "#22C55E"  # Green accent

    st.markdown(
        f"""
        <style>
        /* Global background */
        .stApp {{
            background:
                radial-gradient(circle at 0% 0%, rgba(99, 102, 241, 0.22), transparent 55%),
                radial-gradient(circle at 100% 0%, rgba(236, 72, 153, 0.18), transparent 55%),
                radial-gradient(circle at 50% 100%, rgba(14, 165, 233, 0.2), transparent 60%),
                #020617;
            color: #e5e7eb;
        }}

        /* Main container spacing */
        .reportview-container .main .block-container,
        .main .block-container{{
            padding-top: 1.5rem;
            padding-bottom: 1rem;
        }}

        /* Titles */
        .main-title {{
            font-size: 2.2rem;
            font-weight: 800;
            background: linear-gradient(120deg, {primary_color}, {secondary_color}, {accent_color});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: 0.04em;
        }}
        .subtitle {{
            color: #cbd5f5;
            font-size: 0.95rem;
        }}

        /* Metric cards */
        .metric-card {{
            background: rgba(15, 23, 42, 0.9);
            padding: 14px 18px;
            border-radius: 14px;
            box-shadow:
                0 18px 40px rgba(15, 23, 42, 0.85),
                0 0 0 1px rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.4);
            backdrop-filter: blur(18px);
            transition: all 180ms ease-out;
        }}
        .metric-card:hover {{
            transform: translateY(-2px);
            box-shadow:
                0 25px 60px rgba(37, 99, 235, 0.55),
                0 0 25px rgba(14, 165, 233, 0.55);
            border-color: {secondary_color};
        }}

        /* Metric text */
        [data-testid="stMetricValue"] {{
            color: #e5e7eb !important;
            font-weight: 700;
            font-size: 1.2rem;
        }}
        [data-testid="stMetricLabel"] {{
            color: #9ca3af !important;
            font-weight: 500;
        }}

        /* Buttons */
        .stButton>button {{
            background: radial-gradient(circle at 0% 0%, {primary_color}, {secondary_color});
            color: white;
            border-radius: 999px;
            border: none;
            padding: 0.55rem 1.5rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            box-shadow:
                0 10px 25px rgba(37, 99, 235, 0.55),
                0 0 18px rgba(129, 140, 248, 0.65);
            transition: all 180ms ease-out;
        }}
        .stButton>button:hover {{
            background: linear-gradient(120deg, {accent_color}, {secondary_color});
            box-shadow:
                0 16px 35px rgba(236, 72, 153, 0.8),
                0 0 26px rgba(244, 114, 182, 0.9);
            transform: translateY(-1px) scale(1.01);
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] > div:first-child {{
            background: linear-gradient(180deg, #020617 0%, #020617 50%, #111827 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.35);
        }}
        .sidebar-title {{
            font-weight: 800;
            font-size: 1.1rem;
            margin-bottom: 0.25rem;
        }}
        .sidebar-subtitle {{
            font-size: 0.8rem;
            color: #9ca3af;
        }}
        .sidebar-link a {{
            color: #e5e7eb !important;
            text-decoration: none;
        }}
        .sidebar-link a:hover {{
            color: {secondary_color} !important;
        }}

        .sidebar-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.32rem 0.9rem;
            border-radius: 999px;
            background: radial-gradient(circle at 0% 0%, rgba(99, 102, 241, 0.35), rgba(15, 23, 42, 0.9));
            border: 1px solid rgba(148, 163, 184, 0.55);
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.9);
            font-size: 0.8rem;
        }}
        .sidebar-pill a {{
            color: #e5e7eb !important;
            text-decoration: none;
            font-weight: 600;
            letter-spacing: 0.03em;
        }}
        .sidebar-pill:hover {{
            border-color: {glow_color};
            box-shadow:
                0 14px 30px rgba(34, 197, 94, 0.65),
                0 0 18px rgba(52, 211, 153, 0.8);
        }}
        .sidebar-pill-icon {{
            font-size: 0.9rem;
        }}

        /* Tables */
        thead tr th {{
            background-color: #020817 !important;
            color: #e5e7eb !important;
        }}
        tbody tr td {{
            color: #e5e7eb !important;
        }}

        /* Hide default Streamlit menu/footer for a cleaner look */
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _stat_card(label: str, value: str):
    st.markdown(
        f"""
        <div class="metric-card">
            <div style="font-size:0.78rem; color:#9ca3af; margin-bottom:0.18rem; text-transform:uppercase; letter-spacing:0.08em;">
                {label}
            </div>
            <div style="font-size:1.25rem; font-weight:700; color:#e5e7eb;">
                {value}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(raw_data: pd.DataFrame):
    st.markdown(
        "<div class='main-title'>Lung Cancer Risk Prediction Dashboard</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <p class='subtitle'>
        This application reproduces and productionizes a classical machine learning project
        for predicting lung cancer risk from clinical and lifestyle factors (such as smoking,
        age, shortness of breath, chest pain, etc.). It is built from the original Jupyter
        notebook and extended with a professional interactive interface using Streamlit.
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        _stat_card("Rows", f"{raw_data.shape[0]:,}")

    with col2:
        _stat_card("Features", f"{raw_data.shape[1] - 1}")

    with col3:
        _stat_card("Target", "LUNG_CANCER (Yes / No)")

    with col4:
        _stat_card("Notebook Engine", "Scikit-learn (SVC)")

    st.markdown("### Sample of the Dataset")
    st.dataframe(raw_data.head(10), use_container_width=True)


def render_eda(raw_data: pd.DataFrame):
    st.markdown("### Exploratory Data Analysis")

    st.write("Basic information about the dataset:")
    st.write(raw_data.describe(include="all").T)

    st.markdown("#### Class Distribution (LUNG_CANCER)")
    class_counts = raw_data["LUNG_CANCER"].value_counts()
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.barplot(
        x=class_counts.index,
        y=class_counts.values,
        ax=ax,
        palette="Blues_d",
    )
    ax.set_xlabel("LUNG_CANCER")
    ax.set_ylabel("Count")
    st.pyplot(fig, use_container_width=True)

    st.markdown("#### Correlation Heatmap")
    numeric_cols = raw_data.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 1:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.heatmap(
            raw_data[numeric_cols].corr(),
            cmap="Blues",
            annot=False,
            ax=ax,
        )
        st.pyplot(fig, use_container_width=True)

    st.markdown("#### Feature Distributions")
    feature = st.selectbox(
        "Select a numeric feature to visualize:",
        options=[col for col in numeric_cols if col != "LUNG_CANCER"],
    )
    fig, ax = plt.subplots(figsize=(6, 3))
    sns.histplot(
        data=raw_data,
        x=feature,
        hue="LUNG_CANCER",
        kde=True,
        palette="coolwarm",
        ax=ax,
    )
    st.pyplot(fig, use_container_width=True)


def render_model_performance(metrics_dict):
    st.markdown("### Model Performance (Support Vector Classifier)")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Accuracy", f"{metrics_dict['accuracy']*100:.2f}%")
    with col2:
        st.metric("ROC AUC", f"{metrics_dict['roc_auc']:.3f}")

    st.markdown("#### Confusion Matrix")
    cm = metrics_dict["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No", "Yes"],
        yticklabels=["No", "Yes"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig, use_container_width=True)

    st.markdown("#### ROC Curve")
    y_test = metrics_dict["y_test"]
    y_proba = metrics_dict["y_proba"]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot(fpr, tpr, label=f"ROC AUC = {metrics_dict['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    st.pyplot(fig, use_container_width=True)

    st.markdown("#### Detailed Classification Report")
    report = pd.DataFrame(metrics_dict["classification_report"]).T
    st.dataframe(
        report.style.background_gradient(cmap="Blues"), use_container_width=True
    )


def manual_input_form(raw_data: pd.DataFrame):
    st.markdown("### Predict for a Single Patient")

    col_demo, col_symptoms = st.columns(2)

    with col_demo:
        gender = st.radio("Gender", options=["M", "F"], horizontal=True)
        age = st.slider(
            "Age", int(raw_data["AGE"].min()), int(raw_data["AGE"].max()), 50
        )
        smoking = st.selectbox(
            "Smoking", options=[1, 2], format_func=lambda x: f"Level {x}"
        )
        yellow_fingers = st.selectbox(
            "Yellow Fingers", options=[1, 2], format_func=lambda x: f"Level {x}"
        )
        anxiety = st.selectbox(
            "Anxiety", options=[1, 2], format_func=lambda x: f"Level {x}"
        )
        peer_pressure = st.selectbox(
            "Peer Pressure", options=[1, 2], format_func=lambda x: f"Level {x}"
        )
        chronic = st.selectbox(
            "Chronic Disease", options=[1, 2], format_func=lambda x: f"Level {x}"
        )

    with col_symptoms:
        fatigue = st.selectbox(
            "Fatigue", options=[1, 2], format_func=lambda x: f"Level {x}"
        )
        allergy = st.selectbox(
            "Allergy", options=[1, 2], format_func=lambda x: f"Level {x}"
        )
        wheezing = st.selectbox(
            "Wheezing", options=[1, 2], format_func=lambda x: f"Level {x}"
        )
        alcohol = st.selectbox(
            "Alcohol Consuming", options=[1, 2], format_func=lambda x: f"Level {x}"
        )
        coughing = st.selectbox(
            "Coughing", options=[1, 2], format_func=lambda x: f"Level {x}"
        )
        short_breath = st.selectbox(
            "Shortness of Breath", options=[1, 2], format_func=lambda x: f"Level {x}"
        )
        swallowing = st.selectbox(
            "Swallowing Difficulty", options=[1, 2], format_func=lambda x: f"Level {x}"
        )
        chest_pain = st.selectbox(
            "Chest Pain", options=[1, 2], format_func=lambda x: f"Level {x}"
        )

    input_dict = {
        "GENDER": gender,
        "AGE": age,
        "SMOKING": smoking,
        "YELLOW_FINGERS": yellow_fingers,
        "ANXIETY": anxiety,
        "PEER_PRESSURE": peer_pressure,
        "CHRONIC DISEASE": chronic,
        "FATIGUE ": fatigue,
        "ALLERGY ": allergy,
        "WHEEZING": wheezing,
        "ALCOHOL CONSUMING": alcohol,
        "COUGHING": coughing,
        "SHORTNESS OF BREATH": short_breath,
        "SWALLOWING DIFFICULTY": swallowing,
        "CHEST PAIN": chest_pain,
    }

    return pd.DataFrame([input_dict])


def render_single_prediction(
    model, raw_data: pd.DataFrame, target_encoder: LabelEncoder
):
    input_df = manual_input_form(raw_data)

    # Apply the same preprocessing logic (encode gender)
    gender_encoder = LabelEncoder()
    gender_encoder.fit(raw_data["GENDER"])
    input_df["GENDER"] = gender_encoder.transform(input_df["GENDER"])

    # Use column order from training
    feature_cols = [
        "GENDER",
        "AGE",
        "SMOKING",
        "YELLOW_FINGERS",
        "ANXIETY",
        "PEER_PRESSURE",
        "CHRONIC DISEASE",
        "FATIGUE ",
        "ALLERGY ",
        "WHEEZING",
        "ALCOHOL CONSUMING",
        "COUGHING",
        "SHORTNESS OF BREATH",
        "SWALLOWING DIFFICULTY",
        "CHEST PAIN",
    ]
    input_X = input_df[feature_cols]

    st.markdown("---")
    threshold = st.slider(
        "Decision Threshold for Positive Class (Lung Cancer = Yes)",
        0.1,
        0.9,
        0.5,
        0.05,
    )

    if st.button("Predict Risk", type="primary"):
        proba = model.predict_proba(input_X)[0, 1]
        pred_label = int(proba >= threshold)
        label_text = target_encoder.inverse_transform([pred_label])[0]

        st.markdown("#### Prediction Result")
        st.write(f"**Predicted Class:** `{label_text}`")
        st.write(f"**Probability of Lung Cancer (Yes):** `{proba:.3f}`")

        risk_level = "High Risk" if proba >= threshold else "Lower Risk"
        st.info(
            f"Interpretation: The model considers this case as **{risk_level}** "
            f"given the selected decision threshold."
        )


def render_batch_prediction(
    model, raw_data: pd.DataFrame, target_encoder: LabelEncoder
):
    st.markdown("### Batch Prediction (Upload CSV)")
    st.write(
        "Upload a CSV file with the same structure as the original dataset "
        "(all features except the `LUNG_CANCER` column)."
    )

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is None:
        st.stop()

    try:
        df_new = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        st.stop()

    missing_cols = [
        c
        for c in [
            "GENDER",
            "AGE",
            "SMOKING",
            "YELLOW_FINGERS",
            "ANXIETY",
            "PEER_PRESSURE",
            "CHRONIC DISEASE",
            "FATIGUE ",
            "ALLERGY ",
            "WHEEZING",
            "ALCOHOL CONSUMING",
            "COUGHING",
            "SHORTNESS OF BREATH",
            "SWALLOWING DIFFICULTY",
            "CHEST PAIN",
        ]
        if c not in df_new.columns
    ]
    if missing_cols:
        st.error(f"The following required columns are missing: {missing_cols}")
        st.stop()

    gender_encoder = LabelEncoder()
    gender_encoder.fit(raw_data["GENDER"])
    df_new["GENDER"] = gender_encoder.transform(df_new["GENDER"])

    X_new = df_new[
        [
            "GENDER",
            "AGE",
            "SMOKING",
            "YELLOW_FINGERS",
            "ANXIETY",
            "PEER_PRESSURE",
            "CHRONIC DISEASE",
            "FATIGUE ",
            "ALLERGY ",
            "WHEEZING",
            "ALCOHOL CONSUMING",
            "COUGHING",
            "SHORTNESS OF BREATH",
            "SWALLOWING DIFFICULTY",
            "CHEST PAIN",
        ]
    ]

    proba = model.predict_proba(X_new)[:, 1]
    preds = (proba >= 0.5).astype(int)
    labels = target_encoder.inverse_transform(preds)

    result_df = df_new.copy()
    result_df["predicted_label"] = labels
    result_df["probability_yes"] = proba

    st.markdown("#### Prediction Output")
    st.dataframe(result_df.head(20), use_container_width=True)

    csv_out = result_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Full Predictions as CSV",
        data=csv_out,
        file_name="lung_cancer_predictions.csv",
        mime="text/csv",
    )


def render_project_info():
    st.markdown("### Project & Author Information")

    st.write(
        """
        **Project Overview**  
        This project applies classical machine learning techniques to predict lung cancer
        presence from a structured clinical and lifestyle dataset. The workflow includes:

        - Data loading and duplicate removal  
        - Label encoding for categorical variables (`GENDER`, `LUNG_CANCER`)  
        - Handling class imbalance with SMOTE‑Tomek resampling  
        - Train/test split and training a Support Vector Classifier (SVC)  
        - Evaluation using accuracy, ROC‑AUC, confusion matrix, and a full
          classification report.  

        The original experimentation was done in a Jupyter notebook and then
        transformed into this polished Streamlit application, making it ideal for
        demonstrations, client presentations, and portfolio use.
        """
    )

    st.write(
        """
        **Technical Highlights**  
        - Model: Support Vector Classifier (RBF kernel)  
        - Data balancing: SMOTETomek (combined over/under‑sampling)  
        - Implementation: `scikit-learn`, `pandas`, `numpy`, `seaborn`, `matplotlib`  
        - UI/UX: Fully interactive Streamlit app with custom dark gradient theme,
          glassmorphism metric cards, and clean navigation.
        """
    )

    st.markdown("#### Author Links")
    st.markdown(
        """
        - **LinkedIn**: [Hafsa Ibrahim](https://www.linkedin.com/in/hafsa-ibrahim-ai-mi/)
        - **GitHub**: [HafsaIbrahim5](https://github.com/HafsaIbrahim5)
        """
    )


def main():
    set_page_config()

    with st.sidebar:
        st.markdown(
            "<div class='sidebar-title'>🫁 Lung Cancer ML App</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div class='sidebar-subtitle'>Interactive ML dashboard for lung cancer risk prediction.</div>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        st.markdown("**Sections**")
        page = st.radio(
            "Sections",
            options=[
                "Overview",
                "Data Exploration",
                "Model Performance",
                "Single Prediction",
                "Batch Prediction",
                "Project Info",
            ],
        )

        st.markdown("---")
        st.markdown("**Author**")
        st.markdown(
            """
            <div style="display:flex; flex-direction:column; gap:0.4rem; margin-top:0.25rem;">
              <div class="sidebar-pill">
                <span class="sidebar-pill-icon">🔗</span>
                <a href="https://www.linkedin.com/in/hafsa-ibrahim-ai-mi/" target="_blank">
                  LinkedIn – Hafsa Ibrahim
                </a>
              </div>
              <div class="sidebar-pill">
                <span class="sidebar-pill-icon">💻</span>
                <a href="https://github.com/HafsaIbrahim5" target="_blank">
                  GitHub – HafsaIbrahim5
                </a>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    model, metrics_dict, raw_data, target_encoder = train_model()

    if page == "Overview":
        render_overview(raw_data)
    elif page == "Data Exploration":
        render_eda(raw_data)
    elif page == "Model Performance":
        render_model_performance(metrics_dict)
    elif page == "Single Prediction":
        render_single_prediction(model, raw_data, target_encoder)
    elif page == "Batch Prediction":
        render_batch_prediction(model, raw_data, target_encoder)
    elif page == "Project Info":
        render_project_info()


if __name__ == "__main__":
    main()
