# BurnoutRadar — Workplace Stress Intelligence System

A machine learning web application that predicts workplace burnout risk
and explains the key factors driving each prediction, built on real
survey data collected by the US Centers for Disease Control and Prevention.

---

## Overview

Burnout is one of the most under-detected workplace health issues. Most
people only recognise it after it has already affected their performance,
relationships, and health. This project explores whether machine learning
can identify burnout risk early — and more importantly, explain why a
person is at risk in a way that is actionable and easy to understand.

The system takes a set of workplace and wellbeing inputs from the user,
runs them through a trained Random Forest classifier, and returns a risk
level (Low, Moderate, or High) along with a personalised explanation of
which factors contributed most to that prediction.

---

## Dataset

**Source:** CDC/NIOSH Quality of Work Life Survey, GSS 2022  
**Institution:** National Institute for Occupational Safety and Health,
United States Centers for Disease Control and Prevention  
**Original size:** 4,149 respondents, 1,290 variables  
**After cleaning:** 2,328 employed respondents, 19 features

The GSS Quality of Work Life module has been tracking how work life
affects American workers since 1977. Using a government-backed dataset
was a deliberate choice — it brings credibility, methodological rigour,
and real-world validity that synthetic or crowdsourced datasets cannot
offer.

---

## Data Cleaning

The raw dataset included respondents who were retired, unemployed, or
studying — none of whom answered the work-related questions. These rows
appeared as missing values across all work columns, not because of data
quality issues, but because those questions simply did not apply to them.

The cleaning process involved:

1. Filtering to employed respondents only (wrkstat = 1 or 2), reducing
   the dataset from 4,149 to 2,328 rows
2. Handling the remaining missing values — all under 7% — using column
   median imputation, which is standard practice for Likert-scale data
3. Correcting scale directions so that higher values consistently
   represent higher burnout risk across all features
4. Engineering a composite burnout score from five validated indicators:
   stress frequency, emotional exhaustion, poor mental health days,
   depressive mood, and sleep problems
5. Categorising respondents into Low, Moderate, and High risk groups
   using 33rd and 66th percentile cutoffs, resulting in a near-perfectly
   balanced target variable (799 / 738 / 791)

---

## Machine Learning

**Model:** Random Forest Classifier  
**Accuracy:** 91.6% on held-out test set  
**Train/test split:** 80/20, stratified by class  
**Explainability:** SHAP (SHapley Additive exPlanations)

Random Forest was chosen because it handles mixed feature types well,
is robust to outliers, and produces reliable probability estimates. The
200-tree ensemble also lends itself naturally to SHAP explainability,
which was a core requirement for this project.

The top predictors identified by the model:

| Rank | Feature | Importance |
|------|---------|-----------|
| 1 | Emotional Exhaustion | 30.5% |
| 2 | Work Stress Frequency | 24.8% |
| 3 | Poor Mental Health Days | 10.4% |
| 4 | Sleep Problems | 7.9% |
| 5 | Feeling Depressed | 6.2% |

The finding that emotional exhaustion and stress together account for
over half the model's predictive power aligns with established burnout
literature, particularly the Maslach Burnout Inventory framework.

---

## System Architecture
```
User fills form → FastAPI backend → Random Forest model → SHAP explainer
                                  ↓
                         Risk level + probabilities + top 5 factors
                                  ↓
                         HTML/CSS/JS frontend renders results
```

The backend is built with FastAPI, chosen for its automatic API
documentation, fast performance, and clean integration with Python's
data science ecosystem. The frontend is plain HTML, CSS, and JavaScript
with no frameworks — keeping the stack simple and easy to run anywhere.

---

## Project Structure
```
BurnoutRadar/
├── Data/
│   ├── 2022_spss/              Raw CDC/NIOSH dataset
│   └── cleaned_dataset.csv     Processed dataset (2,328 rows)
├── Notebooks/
│   ├── 01_data_exploration      EDA and cleaning steps
│   └── 02_model_training        Model training and evaluation
├── model/
│   ├── rf_model.pkl             Trained Random Forest
│   ├── feature_cols.pkl         Feature column list
│   └── shap_explainer.pkl       SHAP TreeExplainer
├── backend/
│   └── main.py                  FastAPI application
├── frontend/
│   └── index.html               Web dashboard
└── README.md
```

---

## Running the Project

**1. Install dependencies**
```
pip install fastapi uvicorn scikit-learn shap pandas pyreadstat
```

**2. Start the backend**
```
uvicorn backend.main:app --reload
```

**3. Open the frontend**

Open `frontend/index.html` in any browser. The dashboard connects
to the FastAPI server running on `http://127.0.0.1:8000`.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| POST | `/predict` | Returns risk level, probabilities, and SHAP explanation |

---

## Key Design Decisions

**Why Random Forest over a neural network?**  
Interpretability was a priority. Random Forest with SHAP produces
explanations that are meaningful to non-technical users, which is
essential for a health-facing application.

**Why engineer a burnout score rather than use a single variable?**  
The dataset has no direct burnout label. Building a composite score
from multiple validated psychological indicators is more robust than
relying on any single self-reported measure.

**Why a government dataset?**  
Credibility. A CDC-backed survey with 45 years of methodology behind
it is a fundamentally different foundation than a crowdsourced dataset.
For a health prediction tool, that distinction matters.

---

## Limitations

- The model is trained on US workers and may not generalise to other
  cultural or economic contexts
- Self-reported survey data carries inherent response bias
- The burnout label is engineered rather than clinically validated
- The system is a decision-support tool, not a clinical diagnostic

---

## Technologies Used

Python · FastAPI · scikit-learn · SHAP · pandas · pyreadstat ·
HTML · CSS · JavaScript

---

## Data Citation

Smith, Tom W., Davern, Michael, Freese, Jeremy, and Morgan, Stephen,
General Social Surveys, 1972-2022, NORC at the University of Chicago,
2023. Quality of Work Life Module sponsored by NIOSH/CDC.