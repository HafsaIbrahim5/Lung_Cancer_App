# 🫁 Lung Cancer Risk Prediction App

A **professional**, **modern**, and **visually polished** Machine Learning solution for predicting **lung cancer risk** based on clinical and lifestyle factors.  
Built with **Streamlit** and **Scikit-Learn**, designed to be ready for **GitHub portfolios**, **freelancing platforms**, and **real-world demos**.

---

## 🚀 Live Demo
[🔗 View Live App](https://hbemkafbavpaafkoxyg6jc.streamlit.app/)

Run the Streamlit app locally to explore the full interactive dashboard, do EDA, and make predictions for single patients or whole datasets.

> 💡 Perfect to showcase:
>
> - Data preprocessing & handling imbalance
> - Classical ML modeling (SVC)
> - Professional UI/UX with Streamlit

---

## ✨ Features

### 🎨 Modern UI/UX

- **Clean, minimal, medical-inspired design** (soft blues & teal)
- **Responsive Layout**: Works smoothly on laptops, tablets, and desktops
- **Interactive Sidebar Navigation**: Switch between sections easily
- **Custom CSS Styling**:
  - Styled buttons & metric cards
  - Subtle shadows and rounded cards
  - Organized sections and headings

### 🤖 Machine Learning Capabilities

- **Support Vector Classifier (SVC)**:
  - Tuned hyperparameters (`C=10`, `gamma=0.001`)
  - Trained on balanced data for better generalization
- **Imbalanced Data Handling**:
  - Uses **SMOTETomek** to combine over- and under-sampling
  - Balances YES / NO classes for lung cancer
- **Data Preprocessing**:
  - Duplicate removal
  - Label encoding for `GENDER` and `LUNG_CANCER`
- **Reusable Training Pipeline**:
  - All training logic encapsulated in clean, reusable functions
  - Cached model loading & training via `@st.cache_resource`

### 📊 Interactive Data & Model Visualization

- **Data Overview**
  - Dataset shape & basic statistics
  - Top records preview
- **EDA (Exploratory Data Analysis)**
  - Class distribution of `LUNG_CANCER`
  - Correlation heatmap for numeric features
  - Feature-wise distributions by cancer status
- **Model Evaluation**
  - **Accuracy** and **ROC-AUC** metrics
  - **Confusion Matrix** heatmap
  - **ROC Curve** visualization
  - Full **Classification Report** (precision, recall, F1-score)

### 🔍 Prediction Modes

- **Single Patient Prediction**
  - Interactive form:
    - Gender, Age
    - Smoking, Yellow Fingers, Anxiety, Peer Pressure
    - Chronic Disease, Fatigue, Allergy, Wheezing, Alcohol Consuming
    - Coughing, Shortness of Breath, Swallowing Difficulty, Chest Pain
  - Model outputs:
    - Predicted class: **YES / NO**
    - Probability for `LUNG_CANCER = YES`
  - Adjustable **decision threshold** (0.1–0.9)
  - Risk interpretation (e.g., **High Risk** / **Lower Risk**)

- **Batch Prediction (CSV Upload)**
  - Upload a CSV file with the same feature structure
  - Automatically processes all rows
  - Outputs:
    - `predicted_label` (YES / NO)
    - `probability_yes` (lung cancer probability)
  - **Downloadable results** as a CSV file

---

## 🛠️ Tech Stack

| Component              | Technology                    |
| ---------------------- | ----------------------------- |
| **App Framework**      | Streamlit                     |
| **ML Framework**       | Scikit-Learn                  |
| **Imbalance Handling** | imbalanced-learn (SMOTETomek) |
| **Data Processing**    | Pandas, NumPy                 |
| **Visualization**      | Matplotlib, Seaborn           |
| **Styling**            | Custom CSS inside Streamlit   |

---

## 📂 Project Structure

```bash
lung-cancer-ml-app/
├── lung_ML.ipynb          # Original exploratory & modeling notebook
├── lung_ml_app.py         # Main Streamlit application
├── lung_cancer.csv        # Lung cancer dataset (tabular)
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation (this file)
```
