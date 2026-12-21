import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def render_model_evaluation(dataset):

    st.markdown(
        '<div class="section-label">05 / Model Intelligence</div>',
        unsafe_allow_html=True
    )

    st.title("Model Evaluation")
    st.write(
        "Evaluate StudentIQ's Logistic Regression model "
        "using unseen test records and standard classification metrics."
    )

    if dataset is None:
        st.error("Dataset is unavailable.")
        return

    required = ["studytime", "absences", "G1", "G2", "G3"]

    if not all(column in dataset.columns for column in required):
        st.error("The dataset is missing required columns.")
        return

    data = dataset[required].apply(pd.to_numeric, errors="coerce")
    data = data.dropna()

    X = data[["studytime", "absences", "G1", "G2"]]
    y = (data["G3"] >= 10).astype(int)

    if y.nunique() < 2:
        st.error("Both Pass and Fail records are required for evaluation.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    importance_result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=20,
        random_state=42,
        scoring="accuracy"
    )
    
    importance_df = pd.DataFrame({
        "Feature": [
            "Study Time",
            "Absences",
            "First Period Grade (G1)",
            "Second Period Grade (G2)"
        ],
        "Importance": importance_result.importances_mean,
        "Standard Deviation": importance_result.importances_std
    })
    
    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    st.markdown("---")
    st.subheader("Model Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    c2.metric("Precision", f"{precision * 100:.2f}%")
    c3.metric("Recall", f"{recall * 100:.2f}%")
    c4.metric("F1-Score", f"{f1 * 100:.2f}%")

    st.caption(
        "Precision, Recall and F1-Score above use Pass as the positive class."
    )

    st.markdown("---")
    st.subheader("Confusion Matrix")

    matrix = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(6, 4))

    fig.patch.set_facecolor("#101a14")
    ax.set_facecolor("#101a14")

    image = ax.imshow(matrix, cmap="Greens")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Fail", "Pass"], color="#c0cec4")
    ax.set_yticklabels(["Fail", "Pass"], color="#c0cec4")

    ax.set_xlabel("Predicted Outcome", color="#c0cec4")
    ax.set_ylabel("Actual Outcome", color="#c0cec4")
    ax.set_title("Actual vs Predicted Results", color="#effff2")

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(matrix[i, j]),
                ha="center",
                va="center",
                color="#07110a",
                fontsize=15,
                fontweight="bold"
            )

    fig.colorbar(image, ax=ax)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("---")
    st.subheader("Feature Importance Analysis")
    
    st.write(
        "This chart shows how much model accuracy decreases "
        "when each feature is randomly shuffled. Higher values "
        "indicate greater predictive importance."
    )
    
    fig, ax = plt.subplots(figsize=(9, 4))
    
    ax.barh(
        importance_df["Feature"],
        importance_df["Importance"],
        xerr=importance_df["Standard Deviation"],
        capsize=4
    )
    
    ax.set_xlabel("Mean Decrease in Accuracy")
    ax.set_title("Permutation Feature Importance")
    ax.invert_yaxis()
    
    fig.tight_layout()
    
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    
    st.dataframe(
        importance_df.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")
    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Fail", "Pass"],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )

    st.markdown("---")
    st.subheader("Evaluation Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", len(data))
    col2.metric("Training Records", len(X_train))
    col3.metric("Testing Records", len(X_test))

    st.info(
        "These metrics are calculated using a reproducible 80/20 "
        "train-test split. They evaluate a newly trained instance of "
        "the same Logistic Regression approach, not a direct test of "
        "the already saved model.pkl file."
    )
