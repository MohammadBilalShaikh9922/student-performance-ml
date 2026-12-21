```python
import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from model_evaluation import render_model_evaluation

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="StudentIQ | Academic Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "student_data.csv"

# =========================================================
# CUSTOM DESIGN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 5%, rgba(32, 110, 75, 0.13), transparent 30%),
        radial-gradient(circle at 90% 15%, rgba(24, 80, 110, 0.10), transparent 28%),
        #080d0b;
    color: #edf5ef;
}

[data-testid="stHeader"] {
    background: rgba(8, 13, 11, 0.8);
}

[data-testid="stSidebar"] {
    background: #0c1510;
    border-right: 1px solid rgba(115, 180, 130, 0.15);
}

[data-testid="stSidebar"] * {
    color: #e5eee7;
}

.main .block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #f0f8f2 !important;
}

p, label, span {
    color: #c0cec4;
}

.hero {
    padding: 30px 32px;
    border: 1px solid rgba(104, 210, 135, 0.22);
    border-radius: 22px;
    background: linear-gradient(120deg, #12251a, #101a15 55%, #10201b);
    margin-bottom: 26px;
    position: relative;
    overflow: hidden;
}

.hero:after {
    content: "";
    position: absolute;
    width: 220px;
    height: 220px;
    right: -70px;
    top: -100px;
    border-radius: 50%;
    background: rgba(85, 223, 120, 0.10);
    filter: blur(12px);
}

.eyebrow {
    color: #66e58c;
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 800;
    text-transform: uppercase;
}

.hero h1 {
    font-size: clamp(30px, 4vw, 46px);
    margin: 10px 0 8px 0;
    letter-spacing: -1.5px;
}

.hero p {
    font-size: 15px;
    color: #b6c9bb;
    max-width: 700px;
    margin-bottom: 0;
}

.section-label {
    color: #70e795;
    font-size: 12px;
    letter-spacing: 1.8px;
    font-weight: 800;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.metric-card {
    background: linear-gradient(145deg, #14221a, #101a15);
    border: 1px solid rgba(112, 180, 130, 0.18);
    border-radius: 16px;
    padding: 20px;
    min-height: 120px;
}

.metric-label {
    color: #94aa99;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    color: #f2fff4;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 28px;
    font-weight: 700;
    margin-top: 8px;
}

.metric-note {
    color: #73dc91;
    font-size: 12px;
    margin-top: 4px;
}

.panel {
    background: #101a14;
    border: 1px solid rgba(112, 180, 130, 0.17);
    border-radius: 18px;
    padding: 23px;
    margin-bottom: 18px;
}

.result-pass {
    background: rgba(40, 180, 95, 0.10);
    border: 1px solid rgba(75, 220, 125, 0.45);
    border-radius: 16px;
    padding: 22px;
}

.result-fail {
    background: rgba(220, 75, 75, 0.10);
    border: 1px solid rgba(240, 100, 100, 0.40);
    border-radius: 16px;
    padding: 22px;
}

.result-title {
    font-size: 28px;
    font-weight: 800;
    font-family: 'Space Grotesk', sans-serif;
}

.small-muted {
    color: #91a69a;
    font-size: 13px;
}

div.stButton > button {
    background: linear-gradient(100deg, #42c96c, #63e88b);
    color: #07110a;
    border: none;
    border-radius: 10px;
    min-height: 46px;
    font-weight: 800;
    width: 100%;
    transition: 0.2s ease;
}

div.stButton > button:hover {
    background: #7af09b;
    color: #07110a;
    transform: translateY(-2px);
}

div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(100deg, #42c96c, #63e88b);
    color: #07110a;
    border: none;
    border-radius: 10px;
    min-height: 46px;
    font-weight: 800;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    border-bottom: 1px solid #26382c;
}

.stTabs [data-baseweb="tab"] {
    color: #a9bcae;
    font-weight: 700;
}

.stTabs [aria-selected="true"] {
    color: #71e895 !important;
}

div[data-testid="stMetric"] {
    background: #142019;
    border: 1px solid rgba(112, 180, 130, 0.15);
    border-radius: 14px;
    padding: 16px;
}

div[data-testid="stMetric"] label {
    color: #9fb2a3;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #effff2;
}

hr {
    border-color: rgba(120, 170, 130, 0.15);
}

.footer {
    text-align: center;
    color: #708478;
    font-size: 12px;
    padding: 25px 0 5px 0;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL AND DATA
# =========================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None

    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


@st.cache_data
def load_dataset():
    if not DATASET_PATH.exists():
        return None

    return pd.read_csv(DATASET_PATH, sep=";")


model = load_model()
dataset = load_dataset()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("""
    <div style="padding: 12px 0 24px 0;">
        <div style="font-size: 12px; letter-spacing: 2px;
                    color: #69e58d; font-weight: 800;">
            ACADEMIC INTELLIGENCE
        </div>
        <div style="font-size: 29px; font-weight: 800;
                    font-family: Space Grotesk; color: #f1fff3;">
            Student<span style="color:#63e88b;">IQ</span>
        </div>
        <div style="color:#91a69a; font-size:12px;">
            AI-powered student insights
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "WORKSPACE",
        [
            "Prediction Workspace",
            "Academic Analytics",
            "Model Evaluation",
            "About StudentIQ"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown("**SYSTEM STATUS**")

    if model is not None:
        st.success("Prediction model loaded")
    else:
        st.error("Model file not found")

    if dataset is not None:
        st.success("Dataset connected")
    else:
        st.warning("Dataset unavailable")

    st.markdown("---")
    st.caption("StudentIQ • Version 2.0")
    st.caption("Built with Python & Machine Learning")


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">✦ Intelligent Academic Platform</div>
    <h1>Understand Performance.<br>
    <span style="color:#65e78b;">Improve Potential.</span></h1>
    <p>
        Analyze academic indicators, predict student outcomes,
        identify potential risks and discover opportunities
        for better learning.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# PREDICTION WORKSPACE
# =========================================================

if page == "Prediction Workspace":

    st.markdown(
        '<div class="section-label">01 / Student Assessment</div>',
        unsafe_allow_html=True
    )

    st.subheader("Student Performance Predictor")

    st.write(
        "Enter academic information below to estimate the student's "
        "likelihood of passing."
    )

    if model is None:
        st.error(
            "The trained model could not be found. "
            "Please ensure that model.pkl exists in the project root."
        )
        st.stop()

    with st.form("student_prediction_form"):

        st.markdown("### Academic Information")

        col1, col2 = st.columns(2)

        with col1:
            studytime = st.slider(
                "Weekly Study Time",
                min_value=1,
                max_value=4,
                value=2,
                help="1 = Less than 2 hours, 4 = More than 10 hours"
            )

            absences = st.number_input(
                "Number of Absences",
                min_value=0,
                max_value=100,
                value=3,
                step=1
            )

        with col2:
            g1_input = st.number_input(
                "First Period Grade (G1)",
                min_value=0,
                max_value=30,
                value=15,
                step=1
            )

            g2_input = st.number_input(
                "Second Period Grade (G2)",
                min_value=0,
                max_value=30,
                value=16,
                step=1
            )

        st.markdown("---")

        predict_button = st.form_submit_button(
            "✦ ANALYZE STUDENT PERFORMANCE",
            use_container_width=True
        )

    if predict_button:

        # Convert user-entered marks to dataset's 0–20 scale.
        g1 = (g1_input / 30) * 20
        g2 = (g2_input / 30) * 20

        input_data = np.array([
            [studytime, absences, g1, g2]
        ])

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        classes = list(model.classes_)
        pass_index = classes.index(1)
        pass_probability = float(probabilities[pass_index]) * 100

        confidence = float(np.max(probabilities)) * 100

        # =================================================
        # PREDICTION EXPLAINABILITY
        # =================================================

        feature_names = [
            "Study Time",
            "Absences",
            "First Period Grade (G1)",
            "Second Period Grade (G2)"
        ]

        feature_values = np.array([
            studytime,
            absences,
            g1,
            g2
        ], dtype=float)

        feature_means = dataset[
            ["studytime", "absences", "G1", "G2"]
        ].mean().values

        # Logistic Regression coefficients point toward
        # model.classes_[1]. Orient contributions toward Pass.
        pass_direction = 1 if model.classes_[1] == 1 else -1

        feature_contributions = (
            pass_direction
            * model.coef_[0]
            * (feature_values - feature_means)
        )

        explanation_df = pd.DataFrame({
            "Feature": feature_names,
            "Contribution": feature_contributions
        })

        explanation_df = explanation_df.sort_values(
            by="Contribution",
            ascending=False
        )

        # =================================================
        # RISK ASSESSMENT
        # =================================================

        if absences > 10:
            risk = "High"
            risk_color = "#ff7777"
            risk_description = "Attendance needs attention."

        elif absences > 5:
            risk = "Moderate"
            risk_color = "#f3c969"
            risk_description = "Monitor attendance regularly."

        else:
            risk = "Low"
            risk_color = "#69e58d"
            risk_description = "Attendance is within the lower-risk range."

        # =================================================
        # PERFORMANCE CATEGORY
        # =================================================

        average_marks = (g1 + g2) / 2

        if average_marks < 10:
            category = "Needs Improvement"

        elif average_marks < 15:
            category = "Developing"

        else:
            category = "Strong Performance"

        # =================================================
        # SAVE RESULT
        # =================================================

        st.session_state["student_result"] = {
            "prediction": int(prediction),
            "confidence": confidence,
            "pass_probability": pass_probability,
            "risk": risk,
            "risk_description": risk_description,
            "risk_color": risk_color,
            "category": category,
            "average_marks": average_marks,
            "studytime": studytime,
            "absences": absences,
            "g1": g1,
            "g2": g2,
            "feature_contributions": explanation_df.to_dict("records"),
            "date": datetime.now().strftime("%d %b %Y, %I:%M %p")
        }

    # =====================================================
    # DISPLAY LATEST PREDICTION
    # =====================================================

    result = st.session_state.get("student_result")

    if result:

        st.markdown("---")

        st.markdown(
            '<div class="section-label">02 / Prediction Results</div>',
            unsafe_allow_html=True
        )

        result_col1, result_col2 = st.columns([1.3, 1])

        with result_col1:

            if result["prediction"] == 1:

                st.markdown("""
                <div class="result-pass">
                    <div class="small-muted">PREDICTED OUTCOME</div>
                    <div class="result-title" style="color:#6ce995;">
                        PASS ✓
                    </div>
                    <div class="small-muted">
                        The model predicts a passing outcome.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown("""
                <div class="result-fail">
                    <div class="small-muted">PREDICTED OUTCOME</div>
                    <div class="result-title" style="color:#ff8585;">
                        FAIL !
                    </div>
                    <div class="small-muted">
                        The model predicts a failing outcome.
                    </div>
                </div>
                """, unsafe_allow_html=True)

        with result_col2:

            st.markdown("""
            <div class="panel">
                <div class="small-muted">MODEL CONFIDENCE</div>
                <div class="result-title">{:.1f}%</div>
                <div class="small-muted">
                    Highest predicted class probability
                </div>
            </div>
            """.format(result["confidence"]), unsafe_allow_html=True)

        # =================================================
        # ACADEMIC INDICATORS
        # =================================================

        st.markdown("### Academic Indicators")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric(
                "Pass Probability",
                f'{result["pass_probability"]:.1f}%'
            )

        with c2:
            st.metric("Attendance Risk", result["risk"])

        with c3:
            st.metric("Performance", result["category"])

        with c4:
            st.metric(
                "Average Marks",
                f'{result["average_marks"]:.1f}/20'
            )

        # =================================================
        # PASS PROBABILITY
        # =================================================

        st.markdown("### Pass Probability")

        st.progress(
            int(max(0, min(100, result["pass_probability"])))
        )

        st.caption(
            f'Estimated probability of passing: '
            f'{result["pass_probability"]:.2f}%'
        )

        # =================================================
        # INDIVIDUAL PREDICTION EXPLANATION
        # =================================================

        if result.get("feature_contributions"):

            st.markdown("---")
            st.markdown("### Prediction Explanation")

            st.write(
                "Understand how each academic input influenced the "
                "model's prediction compared with the average values "
                "in the training dataset."
            )

            explanation_display = pd.DataFrame(
                result["feature_contributions"]
            )

            explanation_display["Influence"] = np.where(
                explanation_display["Contribution"] > 0,
                "Pushes toward Pass",
                np.where(
                    explanation_display["Contribution"] < 0,
                    "Pushes toward Fail",
                    "Neutral"
                )
            )

            st.dataframe(
                explanation_display.rename(
                    columns={
                        "Contribution": "Model Contribution"
                    }
                ).round(4),
                use_container_width=True,
                hide_index=True
            )

            fig, ax = plt.subplots(figsize=(9, 4))

            bars = ax.barh(
                explanation_display["Feature"],
                explanation_display["Contribution"]
            )

            ax.axvline(0, linewidth=1)

            ax.set_xlabel(
                "Contribution toward Pass (log-odds)"
            )

            ax.set_title(
                "Individual Prediction Explanation"
            )

            ax.invert_yaxis()

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            fig.tight_layout()

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)

            st.caption(
                "Positive values push the model toward Pass; negative "
                "values push it toward Fail. These values represent "
                "model associations relative to dataset averages, "
                "not proof of cause and effect. They are not percentages."
            )

        # =================================================
        # ACADEMIC PERFORMANCE ANALYSIS
        # =================================================

        st.markdown("### Academic Performance Analysis")

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:

            fig, ax = plt.subplots(figsize=(6, 3.5))

            fig.patch.set_facecolor("#101a14")
            ax.set_facecolor("#101a14")

            bars = ax.bar(
                ["G1", "G2"],
                [result["g1"], result["g2"]],
                width=0.5
            )

            for bar in bars:
                bar.set_color("#58dc80")

            ax.set_ylim(0, 20)
            ax.set_ylabel("Marks out of 20", color="#c0cec4")
            ax.set_title("Examination Comparison", color="#effff2")
            ax.tick_params(colors="#c0cec4")
            ax.spines["bottom"].set_color("#53665a")
            ax.spines["left"].set_color("#53665a")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with chart_col2:

            fig, ax = plt.subplots(figsize=(6, 3.5))

            fig.patch.set_facecolor("#101a14")
            ax.set_facecolor("#101a14")

            ax.bar(
                ["Pass", "Fail"],
                [
                    result["pass_probability"],
                    100 - result["pass_probability"]
                ],
                color=["#58dc80", "#d76c6c"],
                width=0.5
            )

            ax.set_ylim(0, 100)
            ax.set_ylabel("Probability (%)", color="#c0cec4")
            ax.set_title(
                "Predicted Outcome Probability",
                color="#effff2"
            )

            ax.tick_params(colors="#c0cec4")
            ax.spines["bottom"].set_color("#53665a")
            ax.spines["left"].set_color("#53665a")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        # =================================================
        # PERSONALIZED RECOMMENDATIONS
        # =================================================

        st.markdown("### Personalized Study Recommendations")

        if result["prediction"] == 0:

            st.warning(
                "The prediction indicates that additional academic support "
                "may be helpful."
            )

            st.markdown("""
            - Create a consistent daily study schedule.
            - Spend additional time revising difficult topics.
            - Practice previous examination questions.
            - Review mistakes after every practice test.
            - Ask teachers for help with challenging subjects.
            """)

        else:

            st.success(
                "The prediction indicates a passing outcome. "
                "Continue building consistent learning habits."
            )

            st.markdown("""
            - Maintain a regular study routine.
            - Practice advanced questions to strengthen understanding.
            - Revise important concepts every week.
            - Continue monitoring attendance.
            - Set higher academic goals for the next assessment.
            """)

        if result["risk"] != "Low":

            st.info(
                "Attendance recommendation: review missed classes and "
                "create a plan to improve attendance."
            )

        st.caption(
            "Prediction generated on " + result["date"]
        )

        # =================================================
        # DOWNLOAD PREDICTION REPORT
        # =================================================

        report = pd.DataFrame([{
            "Prediction": (
                "Pass" if result["prediction"] == 1 else "Fail"
            ),
            "Model Confidence (%)": round(result["confidence"], 2),
            "Pass Probability (%)": round(
                result["pass_probability"], 2
            ),
            "Attendance Risk": result["risk"],
            "Performance Category": result["category"],
            "Study Time": result["studytime"],
            "Absences": result["absences"],
            "G1 (out of 20)": round(result["g1"], 2),
            "G2 (out of 20)": round(result["g2"], 2),
            "Average Marks": round(result["average_marks"], 2),
            "Generated At": result["date"]
        }])

        st.download_button(
            "⬇ Download Prediction Report (CSV)",
            data=report.to_csv(index=False).encode("utf-8"),
            file_name="studentiq_prediction_report.csv",
            mime="text/csv",
            use_container_width=True
        )

    else:

        st.markdown("""
        <div class="panel">
            <div class="section-label">READY FOR ANALYSIS</div>
            <h3>Start a Student Assessment</h3>
            <p class="small-muted">
                Complete the academic information above and select
                Analyze Student Performance to generate your prediction.
            </p>
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# ACADEMIC ANALYTICS
# =========================================================

elif page == "Academic Analytics":

    st.markdown(
        '<div class="section-label">03 / Academic Intelligence</div>',
        unsafe_allow_html=True
    )

    st.subheader("Dataset Analytics")

    if dataset is None:

        st.warning(
            "The dataset could not be found at "
            "dataset/student_data.csv."
        )

        st.stop()

    required_columns = [
        "studytime", "absences", "G1", "G2", "G3"
    ]

    if not all(
        column in dataset.columns
        for column in required_columns
    ):

        st.error(
            "The dataset does not contain all required academic columns."
        )

        st.stop()

    total_students = len(dataset)
    average_final = dataset["G3"].mean()
    pass_count = int((dataset["G3"] >= 10).sum())
    fail_count = total_students - pass_count

    pass_rate = (
        pass_count / total_students * 100
        if total_students else 0
    )

    k1, k2, k3, k4 = st.columns(4)

    k1.metric("Total Records", f"{total_students:,}")
    k2.metric("Average Final Grade", f"{average_final:.2f}/20")
    k3.metric("Pass Rate", f"{pass_rate:.1f}%")
    k4.metric("Fail Records", f"{fail_count:,}")

    st.markdown("---")
    st.markdown("### Student Performance Distribution")

    chart1, chart2 = st.columns(2)

    with chart1:

        fig, ax = plt.subplots(figsize=(6, 4))

        fig.patch.set_facecolor("#101a14")
        ax.set_facecolor("#101a14")

        ax.bar(
            ["Pass", "Fail"],
            [pass_count, fail_count],
            color=["#58dc80", "#d76c6c"]
        )

        ax.set_ylabel("Number of Students", color="#c0cec4")
        ax.set_title("Pass vs Fail Distribution", color="#effff2")
        ax.tick_params(colors="#c0cec4")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with chart2:

        fig, ax = plt.subplots(figsize=(6, 4))

        fig.patch.set_facecolor("#101a14")
        ax.set_facecolor("#101a14")

        ax.scatter(
            dataset["studytime"],
            dataset["G3"],
            alpha=0.6
        )

        ax.set_xlabel("Study Time", color="#c0cec4")
        ax.set_ylabel("Final Grade (G3)", color="#c0cec4")
        ax.set_title("Study Time vs Final Grade", color="#effff2")
        ax.tick_params(colors="#c0cec4")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    chart3, chart4 = st.columns(2)

    with chart3:

        fig, ax = plt.subplots(figsize=(6, 4))

        fig.patch.set_facecolor("#101a14")
        ax.set_facecolor("#101a14")

        ax.scatter(
            dataset["absences"],
            dataset["G3"],
            alpha=0.6
        )

        ax.set_xlabel("Absences", color="#c0cec4")
        ax.set_ylabel("Final Grade (G3)", color="#c0cec4")
        ax.set_title("Attendance vs Final Grade", color="#effff2")
        ax.tick_params(colors="#c0cec4")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with chart4:

        grade_data = dataset[["G1", "G2", "G3"]].mean()

        fig, ax = plt.subplots(figsize=(6, 4))

        fig.patch.set_facecolor("#101a14")
        ax.set_facecolor("#101a14")

        ax.plot(
            grade_data.index,
            grade_data.values,
            marker="o",
            linewidth=3
        )

        ax.set_ylim(0, 20)
        ax.set_ylabel("Average Grade", color="#c0cec4")
        ax.set_title("Average Grade Progression", color="#effff2")
        ax.tick_params(colors="#c0cec4")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("### Dataset Preview")

    st.dataframe(
        dataset.head(15),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇ Download Academic Dataset",
        data=dataset.to_csv(index=False).encode("utf-8"),
        file_name="studentiq_academic_dataset.csv",
        mime="text/csv"
    )


# =========================================================
# MODEL EVALUATION
# =========================================================

elif page == "Model Evaluation":

    render_model_evaluation(dataset)


# =========================================================
# ABOUT PAGE
# =========================================================

elif page == "About StudentIQ":

    st.markdown(
        '<div class="section-label">04 / Platform Overview</div>',
        unsafe_allow_html=True
    )

    st.subheader("About StudentIQ")

    st.markdown("""
    <div class="panel">
        <h2 style="color:#6ce995 !important;">
            Academic Intelligence Platform
        </h2>
        <p>
            StudentIQ is a Machine Learning-powered academic analysis
            application designed to estimate student performance,
            identify potential academic risks and provide useful
            learning recommendations.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### How the Prediction Engine Works")

    steps = [
        (
            "01",
            "Input Collection",
            "Study time, attendance and previous examination marks are collected."
        ),
        (
            "02",
            "Feature Processing",
            "The entered academic information is converted into the format expected by the trained model."
        ),
        (
            "03",
            "Machine Learning",
            "A Logistic Regression classifier estimates the student's academic outcome."
        ),
        (
            "04",
            "Result Analysis",
            "The application displays the predicted result, probabilities and academic indicators."
        ),
        (
            "05",
            "Study Recommendations",
            "Recommendations are provided to encourage stronger learning habits."
        )
    ]

    for number, heading, description in steps:

        st.markdown(f"""
        <div class="panel">
            <span style="color:#65e78b;font-weight:800;">
                {number}
            </span>

            <strong style="font-size:17px;margin-left:12px;color:#f0fff2;">
                {heading}
            </strong>

            <p class="small-muted" style="margin:8px 0 0 30px;">
                {description}
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Technology Stack")

    technologies = [
        "Python",
        "Streamlit",
        "Scikit-learn",
        "Pandas",
        "NumPy",
        "Matplotlib",
        "Logistic Regression"
    ]

    cols = st.columns(4)

    for index, technology in enumerate(technologies):

        with cols[index % 4]:

            st.markdown(f"""
            <div class="metric-card" style="text-align:center;
                 min-height:65px;padding:15px;margin-bottom:12px;">
                <strong style="color:#79e99a;">
                    {technology}
                </strong>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    st.info(
        "StudentIQ is an educational and portfolio project. "
        "Its predictions are estimates based on the available dataset "
        "and should not be treated as definitive judgments of a student's "
        "academic ability or future."
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    STUDENTIQ • ACADEMIC INTELLIGENCE PLATFORM<br>
    Built with Python, Streamlit & Machine Learning
</div>
""", unsafe_allow_html=True)
```
