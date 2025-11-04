# 🎓 Campus Placement Prediction

This project predicts whether a student is likely to be placed based on their academic and skill-related profile using **Machine Learning**. The model is deployed using **Streamlit** for easy interaction and visualization.

---

## 🚀 Overviewgit

Campus placement plays a crucial role in students’ career planning.
This project uses a dataset of student records containing features such as CGPA, internships, certifications, aptitude score, and more to predict **placement status (Placed / Not Placed)**.

---

## 🧠 Features

* Predicts if a student is likely to be placed based on input parameters
* Interactive **Streamlit web app**
* Trained using **Random Forest** and **Gradient Boosting** classifiers
* Includes preprocessing, feature scaling, and SMOTE balancing
* Displays **confidence score** for each prediction

---

## 📊 Dataset

The dataset used includes the following columns:

| Feature                   | Description                                    |
| ------------------------- | ---------------------------------------------- |
| CGPA                      | Student’s Cumulative Grade Point Average       |
| Internships               | Number of internships completed                |
| Projects                  | Number of projects completed                   |
| Workshops/Certifications  | Number of workshops or certifications attended |
| AptitudeTestScore         | Score in the aptitude test (out of 100)        |
| SoftSkillsRating          | Soft skills rating (1–5)                       |
| ExtracurricularActivities | Yes/No indicating participation                |
| PlacementTraining         | Yes/No indicating training completion          |
| SSC_Marks                 | 10th grade marks (%)                           |
| HSC_Marks                 | 12th grade marks (%)                           |
| PlacementStatus           | Target variable – Placed or NotPlaced          |

---

## ⚙️ Tech Stack

* **Python**
* **Pandas**, **NumPy**
* **Scikit-learn**
* **Joblib**
* **Streamlit**

---

## 🧩 Project Structure

```
campus-placement-ml/
│
├── data/
│   └── placement_data.csv
│
├── models/
│   ├── placement_model_v2.pkl
│   ├── scaler_v2.pkl
│   └── label_encoders_v2.pkl
│
├── app.py
├── train_model_v2.py
├── requirements.txt
└── README.md
```

---

## 🧮 Model Training

1. Preprocessed the dataset
2. Encoded categorical features
3. Balanced data using **SMOTE**
4. Scaled numeric features
5. Trained multiple models (**Random Forest**, **Gradient Boosting**)
6. Tuned hyperparameters using **GridSearchCV**
7. Achieved test accuracy of ~**88–90%**

---

## 💻 Running the App

### 1️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Run Streamlit app

```bash
streamlit run app.py
```

Then open the URL displayed in your terminal (usually [http://localhost:8501](http://localhost:8501)).

---

## 🧠 How It Works

1. The user enters student details (CGPA, aptitude score, etc.)
2. The app encodes categorical values and scales features
3. The trained ML model predicts the placement likelihood
4. The result and confidence score are displayed instantly

---

## 🌟 Example Output

```
🎉 Prediction: The student is LIKELY TO BE PLACED!
Confidence: 92.3%
```