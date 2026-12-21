# 🎓 StudentIQ
### AI-Powered Student Performance Prediction & Academic Analytics

<p align="center">
  <strong>Transforming Student Data into Meaningful Academic Insights.</strong>
</p>

<p align="center">
  <a href="https://student-performance-sys.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_LIVE_DEMO-Open_StudentIQ-55df78?style=for-the-badge" alt="Live Demo"/>
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/Machine_Learning-Logistic_Regression-8A2BE2?style=flat-square"/>
  <img src="https://img.shields.io/badge/Status-Completed-2ea44f?style=flat-square"/>
</p>

---

## 🌐 Explore the Project

<p align="center">
  <a href="https://student-performance-sys.streamlit.app/">
    <img src="https://img.shields.io/badge/TRY_STUDENTIQ-55df78?style=for-the-badge&logo=streamlit&logoColor=black" alt="Try StudentIQ"/>
  </a>
  <a href="https://github.com/MohammadBilalShaikh9922/student-performance-ml">
    <img src="https://img.shields.io/badge/VIEW_SOURCE_CODE-181717?style=for-the-badge&logo=github" alt="Source Code"/>
  </a>
</p>

## 💡 About StudentIQ

**StudentIQ** is an interactive machine learning and academic analytics application designed to predict student performance and provide meaningful insights into educational data.

Built using Python, Scikit-learn, and Streamlit, the application analyzes academic indicators such as study time, absences, and previous examination grades to estimate whether a student is likely to pass or fail.

But StudentIQ goes beyond simple predictions.

It combines machine learning, data visualization, model evaluation, explainability, and personalized recommendations into one unified dashboard.

### 🎯 The Mission

To demonstrate how data science and machine learning can help transform raw academic data into understandable insights that support better educational analysis.

---

## ✨ Application Features

### 🧠 01 — Intelligent Performance Prediction

- Predict student outcomes using Logistic Regression.
- Classify students into Pass or Fail categories.
- Calculate pass probability.
- Display prediction confidence.
- Analyze academic performance using multiple input features.

### 🔍 02 — Prediction Explainability

Understand why the model produces a particular prediction.

- Individual feature contribution analysis.
- Positive and negative model contributions.
- Pass-oriented and fail-oriented influence indicators.
- Interactive contribution visualization.
- Explanation based on dataset feature averages.

### 📊 03 — Academic Analytics

Explore the student dataset through an interactive analytics dashboard.

- Dataset overview and statistics.
- Academic performance analysis.
- Study-time insights.
- Attendance analysis.
- Data visualizations.
- Dataset preview and CSV download.

### ⚙️ 04 — Model Evaluation

Understand the performance of the machine learning model.

- Accuracy, precision, recall, and F1-score.
- Confusion matrix.
- Classification report.
- Permutation feature importance.
- Feature importance visualization.

### 💬 05 — Personalized Recommendations

Generate understandable academic suggestions based on prediction results.

- Study improvement recommendations.
- Attendance risk analysis.
- Performance categorization.
- Average marks analysis.

### 📥 06 — Downloadable Reports

- Export prediction results.
- Download generated reports in CSV format.
- Keep prediction information for further analysis.

### 🎨 07 — Modern Dashboard Experience

- Premium dark-green interface.
- StudentIQ branding.
- Sidebar navigation.
- Dedicated analytics and evaluation pages.
- Organized prediction workspace.

---

## 🖥️ Dashboard Modules

| Module | Description |
|---|---|
| 🧠 Prediction Workspace | Predict student academic outcomes |
| 📊 Academic Analytics | Explore student dataset insights |
| ⚙️ Model Evaluation | Evaluate model performance |
| ℹ️ About StudentIQ | Project information and technology overview |

---

## 🛠️ Technology Stack

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,sklearn&theme=dark" alt="Python and machine learning"/>
</p>

| Technology | Application |
|---|---|
| **Python** | Core development |
| **Streamlit** | Interactive dashboard |
| **Pandas** | Data manipulation |
| **NumPy** | Numerical operations |
| **Scikit-learn** | Machine learning and evaluation |
| **Matplotlib** | Data visualization |
| **Pickle** | Model serialization |
| **Git & GitHub** | Version control |
| **Streamlit Cloud** | Deployment |

---

## 🤖 Machine Learning Architecture

### Algorithm: Logistic Regression

StudentIQ uses Logistic Regression as its binary classification algorithm.

### Input Features

| Feature | Description |
|---|---|
| Study Time | Weekly student study-time category |
| Absences | Number of school absences |
| G1 | First-period examination grade |
| G2 | Second-period examination grade |

### Prediction Target

The final examination grade, G3, determines the target class:

| Condition | Classification |
|---|---|
| G3 ≥ 10 | 🟢 Pass |
| G3 < 10 | 🔴 Fail |

### 🔄 Machine Learning Workflow

```mermaid
flowchart TD
    A[Student Performance Dataset] --> B[Data Preparation]
    B --> C[Feature Selection]
    C --> D[Logistic Regression Training]
    D --> E[Trained Model]
    E --> F[StudentIQ Streamlit Dashboard]
    F --> G[Student Input]
    G --> H[Performance Prediction]
    H --> I[Pass / Fail Result]
    H --> J[Prediction Explainability]
    H --> K[Academic Recommendations]
```

---

## 📂 Project Structure

```text
student-performance-ml/
│
├── 📄 app.py
├── 📄 train_model.py
├── 📄 evaluate_model.py
├── 📄 model_evaluation.py
├── 📄 visualize.py
├── 📦 model.pkl
├── 📄 requirements.txt
├── 📄 README.md
├── 📄 Procfile
│
├── 📁 dataset/
│   └── student_data.csv
│
├── 📁 static/
│   ├── chart.png
│   ├── chart2.png
│   ├── logo.png
│   └── style.css
│
└── 📁 templates/
    ├── dashboard.html
    ├── index.html
    └── result.html
```

---

## 🚀 Run StudentIQ Locally

### 1. Clone the repository

```bash
git clone https://github.com/MohammadBilalShaikh9922/student-performance-ml.git
```

### 2. Navigate to the project directory

```bash
cd student-performance-ml
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Launch the application

```bash
streamlit run app.py
```

Open the application:

`http://localhost:8501`

---

## 📚 Dataset Information

StudentIQ uses the Student Performance Dataset containing academic, demographic, and social information about students.

The dataset includes:

- Student study time.
- School absences.
- Previous examination grades.
- Family and educational background.
- Student activities.
- Other academic and personal attributes.

The selected academic features are used by the prediction model.

---

## 📈 Model Evaluation & Explainability

StudentIQ incorporates model evaluation and prediction explanation to make the machine learning workflow more transparent.

**Evaluation metrics:**
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Classification report

**Feature analysis:**
- Permutation importance.
- Logistic Regression feature contributions.
- Direction of influence toward Pass or Fail.

*Note: Feature contributions represent model associations relative to dataset averages. They are not causal explanations or percentage changes in pass probability. The evaluation dashboard uses a separate fixed-seed train/test split, so its metrics are not necessarily measurements of the exact saved model.*

---

## 🔮 Future Scope

Possible future enhancements include:

- Comparing multiple classification algorithms.
- More comprehensive student datasets.
- Advanced explainable AI techniques.
- Student performance trend analysis.
- More detailed academic reporting.
- Additional interactive visualizations.

---

## ⚠️ Disclaimer

StudentIQ is an educational machine learning project developed for learning, demonstration, and academic analysis.

Its predictions are estimates based on the available dataset and selected model features. They are not guaranteed academic outcomes and should not be used as the sole basis for real educational decisions.

---

## 👨‍💻 Developed By

<p align="center">
  <strong>Mohammad Bilal Shaikh</strong><br/>
  B.E. Computer Engineering<br/>
  Marathwada Mitramandal Institute of Technology, Pune
</p>

<p align="center">
  <a href="https://github.com/MohammadBilalShaikh9922">
    <img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white"/>
  </a>
  <a href="https://www.linkedin.com/in/mohammad-bilal-shaikh-2a73b3327/">
    <img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white"/>
  </a>
  <a href="mailto:bilalshaikh1339@gmail.com">
    <img src="https://img.shields.io/badge/Email-EA4335?style=for-the-badge&logo=gmail&logoColor=white"/>
  </a>
</p>

---

<p align="center">
  <strong>🎓 StudentIQ</strong><br/>
  <em>Turning Academic Data into Meaningful Insights.</em>
</p>

<p align="center">
  ⭐ If you find this project interesting, consider giving the repository a star!
</p>
