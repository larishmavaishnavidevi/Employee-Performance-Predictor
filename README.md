# Employee Performance Predictor using Data Analytics

## 📌 Project Overview
An AI-driven system designed to forecast employee performance bands (High, Medium, Low) using historical HR data signals. [cite_start]This tool helps HR managers identify top talent and provide early intervention for employees needing training[cite: 198, 496].

## 🛠️ Tech Stack
* [cite_start]**Language:** Python [cite: 143]
* [cite_start]**Libraries:** Scikit-Learn, Pandas, Numpy, Matplotlib, Seaborn [cite: 37, 442-445]
* [cite_start]**Model:** Random Forest Classifier (with class-balanced optimization) [cite: 332, 462]

## 🏗️ Architecture
1. [cite_start]**Data Ingestion:** Synthetic HR dataset generation[cite: 99].
2. [cite_start]**EDA:** Analyzing correlations between training, delivery rates, and performance[cite: 63, 261].
3. [cite_start]**Preprocessing:** Pipeline with Robust Scaling and One-Hot Encoding[cite: 282, 314].
4. [cite_start]**Modeling:** Trained on 80% data, evaluated on 20% hold-out set [cite: 255-256].
5. [cite_start]**Inference:** Simulation script for real-time performance forecasting [cite: 110-111].

## 📊 Results
* [cite_start]**Accuracy:** ~47% (Baseline model using synthetic random data)[cite: 162].
* [cite_start]**Key Finding:** Model shows high recall (0.83) for Medium performers, serving as a stable baseline for further feature tuning[cite: 146].

## 🚀 How to Run
1. Clone the repo: `git clone <your-repo-link>`
2. Setup environment: `python -m venv venv`
3. Install dependencies: `pip install -r requirements.txt`
4. Run Trainer: `python train_model.py`
5. [cite_start]Run Prediction: `python predict_new.py` [cite: 145]