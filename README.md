# 🎓 StudentIQ – Student Performance Prediction System

<p align="center">
  <strong>An intelligent machine learning application for predicting student academic performance and generating data-driven insights.</strong>
</p>

<p align="center">
  <a href="https://student-performance-sys.streamlit.app/">🚀 Live Demo</a>
</p>

---

## 📌 Project Overview

**StudentIQ** is a machine learning-based student performance prediction system built using Python and Streamlit.

The application analyzes students' academic information, including study time, absences, and previous examination grades, to predict whether a student is likely to pass or fail.

Beyond prediction, StudentIQ provides academic analytics, model evaluation, feature importance, prediction explanations, and personalized recommendations through an interactive dashboard.

The goal is to demonstrate how machine learning and data analytics can support better understanding of academic performance.

## 🚀 Live Application

**Try StudentIQ here:**

https://student-performance-sys.streamlit.app/

## ✨ Key Features

### 1. Student Performance Prediction
- Predicts whether a student is likely to Pass or Fail.
- Uses study time, absences, and previous examination grades.
- Displays prediction confidence.
- Calculates the probability of passing.

### 2. Prediction Explainability
- Explains how individual input features influence a prediction.
- Displays feature contribution values.
- Identifies factors pushing the prediction toward Pass or Fail.
- Includes a contribution visualization.
- Helps users understand the model's decision.

### 3. Academic Analytics Dashboard
- Dataset overview and statistics.
- Academic performance visualizations.
- Attendance and study-time analysis.
- Dataset preview.
- Dataset download functionality.

### 4. Model Evaluation
- Model accuracy and evaluation metrics.
- Confusion matrix.
- Classification report.
- Feature importance analysis.
- Permutation importance visualization.

### 5. Personalized Recommendations
- Provides academic improvement suggestions.
- Highlights potential attendance-related risks.
- Displays performance categories and average marks.

### 6. Downloadable Reports
- Generates downloadable student prediction reports.
- Exports prediction information in CSV format.

### 7. Interactive Dashboard
- Modern dark-green StudentIQ interface.
- Sidebar-based navigation.
- Dedicated prediction, analytics, evaluation, and information pages.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Pandas | Data processing and analysis |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualization |
| Pickle | Model serialization |
| Git and GitHub | Version control and project hosting |
| Streamlit Cloud | Application deployment |

## 🤖 Machine Learning Model

StudentIQ uses a **Logistic Regression** classification model.

### Input Features

The prediction model uses four main features:

1. **Study Time** – Student's weekly study-time category.
2. **Absences** – Number of school absences.
3. **G1** – First-period examination grade.
4. **G2** – Second-period examination grade.

### Target Variable

The target is based on the final examination grade (G3):

- **Pass:** G3 ≥ 10
- **Fail:** G3 < 10

### Model Workflow

1. Load the student performance dataset.
2. Select relevant academic features.
3. Prepare the target variable.
4. Train the Logistic Regression model.
5. Save the trained model.
6. Load the model into the Streamlit application.
7. Generate predictions using student inputs.
8. Display prediction results and explanations.

**Note:** The model evaluation dashboard performs its own train/test evaluation using a fixed random seed. Its evaluation metrics should not be interpreted as measurements from the exact saved model artifact.

## 📂 Project Structure

```text
student-performance-ml/
│
├── app.py
├── train_model.py
├── evaluate_model.py
├── model_evaluation.py
├── visualize.py
├── model.pkl
├── requirements.txt
├── README.md
├── Procfile
│
├── dataset/
│   └── student_data.csv
│
├── static/
│   ├── chart.png
│   ├── chart2.png
│   ├── logo.png
│   └── style.css
│
└── templates/
    ├── dashboard.html
    ├── index.html
    └── result.html
```

## ⚙️ Installation and Setup

Follow these steps to run StudentIQ locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/MohammadBilalShaikh9922/student-performance-ml.git
```

### Step 2: Navigate to the Project Folder

```bash
cd student-performance-ml
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser, normally at:

```text
http://localhost:8501
```

## 📊 Dataset

The project uses the Student Performance Dataset, containing academic and demographic information about students.

The dataset includes information such as:

- Study time
- School absences
- Previous examination grades
- Family and educational background
- Student activities
- Other academic and personal attributes

The dataset is used for training and analyzing student performance.

## 📈 Model Evaluation and Explainability

StudentIQ includes tools to understand and evaluate the machine learning model.

Evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Classification report
- Permutation feature importance

Prediction explainability uses Logistic Regression coefficients and feature values relative to dataset averages to show how inputs influence the model's prediction.

These contributions represent model associations, not proof of causation or percentage changes in pass probability.

## 🎯 Project Objectives

- Apply machine learning to an educational problem.
- Predict student academic performance.
- Explore important factors associated with student outcomes.
- Build an interactive data analytics dashboard.
- Demonstrate model evaluation and explainability.
- Provide understandable academic insights through visualizations.

## 🔮 Future Improvements

Potential future enhancements include:

- Additional machine learning algorithms.
- More comprehensive student datasets.
- Advanced model comparison.
- Improved prediction explanations.
- Student performance trend analysis.
- More detailed academic reporting.

## ⚠️ Disclaimer

StudentIQ is an educational machine learning project and demonstration application.

Predictions are based on the available dataset and selected model features. They should not be treated as guaranteed academic outcomes or used as the sole basis for real educational decisions.

## 👨‍💻 Author

**Mohammad Bilal Shaikh**

B.E. Computer Engineering  
Marathwada Mitramandal Institute of Technology, Pune

- **GitHub:** [MohammadBilalShaikh9922](https://github.com/MohammadBilalShaikh9922)
- **LinkedIn:** [Mohammad Bilal Shaikh](https://www.linkedin.com/in/mohammad-bilal-shaikh-2a73b3327/)
- **Email:** bilalshaikh1339@gmail.com

---

<p align="center">
  <strong>StudentIQ – Turning Academic Data into Meaningful Insights.</strong>
</p>
