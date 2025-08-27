# Credit Scoring App — Streamlit Template

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Made with Streamlit](https://img.shields.io/badge/Made%20with-Streamlit-FF4B4B.svg)](https://streamlit.io)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)](https://scikit-learn.org/)

> Build, evaluate, and deploy a **Credit Scoring** model with **Streamlit + scikit-learn**.  
> Includes a demo dataset, training pipeline, metrics, and an interactive prediction UI.

<img src="assets/screenshot_banner.png" alt="Credit Scoring App — Streamlit Template" width="800"/>

## ✨ Features
- Preprocessing pipeline (`SimpleImputer` + `StandardScaler`)
- Logistic Regression baseline
- Train/validation split
- Metrics: Accuracy, ROC-AUC, Confusion Matrix, Classification Report
- Interactive **Predict** tab with probability → risk bucket

## 📦 Quick Start
```bash
git clone https://github.com/YOUR-USERNAME/credit-scoring-streamlit.git
cd credit-scoring-streamlit
pip install -r requirements.txt
streamlit run app.py
```

> Replace `YOUR-USERNAME` with your GitHub handle.

## 📁 Data
Works out-of-the-box with `sample_data.csv`.  
Or upload your own CSV with these columns:

- `RevolvingUtilizationOfUnsecuredLines`
- `age`
- `DebtRatio`
- `MonthlyIncome`
- `NumberOfOpenCreditLinesAndLoans`
- `NumberOfTimes90DaysLate`
- `NumberRealEstateLoansOrLines`
- `NumberOfDependents`
- `SeriousDlqin2yrs` (0/1 target)

## 🧭 Roadmap
- [ ] Persist trained model with `joblib`
- [ ] Add SHAP-based feature explainability
- [ ] Add Dockerfile for containerized deploy
- [ ] Add Power BI integration examples

## 🤝 Contributing
PRs welcome! Please open an issue first to discuss major changes.

## 📝 License
MIT — see [LICENSE](LICENSE).