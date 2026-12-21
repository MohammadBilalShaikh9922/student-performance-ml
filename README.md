
# 📊 Student Performance Prediction System

<p align="center">
  <strong>Predict Performance. Identify Risks. Support Better Learning.</strong>
</p>

<p align="center">
  <a href="https://student-performance-ml-gkgnyuie9zyfjsh29whgeo.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Launch%20Application-ff4b4b?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo">
  </a>
  <a href="https://github.com/MohammadBilalShaikh9922/student-performance-ml">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub">
  </a>
</p>

---

## 🚀 Overview

The **Student Performance Prediction System** is a Machine Learning-based web application developed using Python and Streamlit.

The application predicts whether a student is likely to pass or fail based on academic and behavioral factors such as study time, absences, and previous examination marks.

It uses a Logistic Regression classification model to analyze student information and generate predictions with confidence scores.

The platform also identifies potential academic risk levels, categorizes student performance, and provides suggested study plans to encourage better learning habits.

🔗 **Live Application:**  
https://student-performance-ml-gkgnyuie9zyfjsh29whgeo.streamlit.app/

---

## ✨ Features

### 🎯 Student Performance Prediction
- Predicts student outcomes (Pass / Fail).
- Uses a trained Machine Learning classification model.
- Accepts academic and behavioral inputs.
- Displays prediction confidence scores.

### 📚 Academic Input Analysis
Users can provide:
- Study time (scale of 1–4).
- Number of absences.
- First-period examination marks (G1).
- Second-period examination marks (G2).

### ⚠️ Risk Level Detection
- Identifies potential attendance-related risks.
- Flags students with more than 10 absences as high risk.
- Displays a simple risk indicator.

### 🧠 Student Performance Categorization
Classifies students into three categories:

- **Weak Student:** Average marks below 10.
- **Average Student:** Average marks from 10 to below 15.
- **Excellent Student:** Average marks of 15 or above.

### 📖 Suggested Study Plans
Provides study recommendations based on predicted outcomes.

- Study-time suggestions.
- Focus on weaker subjects.
- Reducing distractions.
- Maintaining academic consistency.
- Practicing advanced problems.

### 📊 Performance Visualization
- Visual comparison of G1 and G2 examination marks.
- Graphical representation using Matplotlib.
- Easy-to-understand prediction results.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Algorithm | Logistic Regression |
| Frontend / UI | Streamlit |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib |
| Model Serialization | Pickle |
| Dataset Format | CSV |
| Deployment | Streamlit Community Cloud |
| Version Control | Git & GitHub |

---

## 🧠 Machine Learning Workflow

The project follows a supervised Machine Learning classification workflow.

**1. Dataset Loading**

The student dataset is loaded from `dataset/student_data.csv`.

**2. Feature Selection**

The following features are selected:

- Study time
- Absences
- First-period grade (G1)
- Second-period grade (G2)

**3. Target Creation**

The final grade (G3) is used to create a binary classification target:

- Pass: G3 ≥ 10
- Fail: G3 < 10

**4. Data Splitting**

The dataset is divided into training and testing subsets using an 80:20 split.

**5. Model Training**

A Logistic Regression classifier is trained using Scikit-learn.

**6. Model Evaluation**

The model's accuracy is calculated using the testing dataset.

**7. Model Saving**

The trained model is saved as `model.pkl` using Pickle.

**8. Prediction**

The Streamlit application loads the trained model and predicts student performance based on user inputs.

---

## 📂 Project Structure

```text
student-performance-ml/
│
├── app.py
│
├── train_model.py
│
├── visualize.py
│
├── model.pkl
│
├── dataset/
│   └── student_data.csv
│
├── static/
│
├── templates/
│
├── requirements.txt
│
├── Procfile
│
├── .gitignore
│
└── README.md
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/MohammadBilalShaikh9922/student-performance-ml.git
```

### 2. Navigate to the Project Directory

```bash
cd student-performance-ml
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Mac / Linux:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Train the Machine Learning Model (Optional)

```bash
python train_model.py
```

This trains the Logistic Regression model and saves the resulting model as `model.pkl`.

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

---

## 📊 Dataset

The project uses a student academic performance dataset stored at:

`dataset/student_data.csv`

The dataset contains information about student study habits, attendance, examination grades, and final academic outcomes.

Selected features are used to train the classification model.

---

## 🚀 Live Demo

Try the Student Performance Prediction System:

### 👉 https://student-performance-ml-gkgnyuie9zyfjsh29whgeo.streamlit.app/

Enter student information and explore the predicted academic outcome.

---

## 🔮 Future Improvements

Potential future enhancements include:

- More advanced classification algorithms.
- Model comparison and performance evaluation.
- Interactive academic performance dashboards.
- Subject-wise performance analysis.
- Improved student risk assessment.
- More personalized study recommendations.
- Historical prediction tracking.
- Explainable AI for understanding predictions.

---

## 👨‍💻 Developer

**Mohammad Bilal Shaikh**

B.E. Computer Engineering Student  
Marathwada Mitramandal Institute of Technology, Pune

- GitHub: [MohammadBilalShaikh9922](https://github.com/MohammadBilalShaikh9922)
- LinkedIn: [Mohammad Bilal Shaikh](https://www.linkedin.com/in/mohammad-bilal-shaikh-2a73b3327/)
- Email: bilalshaikh1339@gmail.com

---

## 📜 Disclaimer

This project is developed for educational and portfolio purposes.

Predictions are based on a trained Machine Learning model and the limited features provided. They should not be treated as definitive judgments of a student's actual academic ability or future performance.

---

<p align="center">
  <strong>📊 Student Performance Prediction System</strong>
  <br>
  Predict. Analyze. Improve.
  <br><br>
  Made with ❤️ by Mohammad Bilal Shaikh
</p>
