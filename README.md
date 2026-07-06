# FitPredict — Fitness Engagement Intelligence Dashboard

A professional web application that predicts user engagement levels from fitness activity data using a **Random Forest** classifier trained on the Fitbit dataset.

---

## 📁 Project Structure

```
fitness_app/
├── app.py               # Flask backend + API routes
├── train_model.py       # Model training script
├── requirements.txt     # Python dependencies
├── data/
│   └── dailyActivity.csv    # Fitbit dataset (940 records)
├── models/              # Saved model files (auto-generated)
├── templates/
│   └── index.html       # Full dashboard UI
└── README.md
```

---

## ⚙️ Setup & Run

### Step 1 — Install Python dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Train the model
```bash
python train_model.py
```
This trains the Random Forest model and saves it to the `models/` folder.
Expected accuracy: **~99.47%**

### Step 3 — Run the web app
```bash
python app.py
```
Open your browser at: **http://localhost:5000**

---

## 🧠 Model Details

| Detail | Value |
|--------|-------|
| Algorithm | Random Forest (100 trees) |
| Accuracy | 99.47% |
| Classes | High / Medium / Low |
| Features | Steps, Distance, Active Minutes, Sedentary Minutes, Calories |

### Engagement Labels
- **High**: ≥10,000 steps OR ≥60 active minutes
- **Medium**: ≥5,000 steps OR ≥30 active minutes
- **Low**: Below medium thresholds

---

## 🌟 Features

- **Predict** engagement level from activity input with confidence scores
- **Analytics Dashboard** with feature importances, donut chart, and metrics
- **Save Entries** — store new user data to `data/new_entries.csv`
- **Stored Entries Table** — view all previously saved predictions
- **Retrain** the model with one click to incorporate new data

---

## 📊 Dataset

Source: Fitbit Fitness Tracker Data (Kaggle)
- Period: April–May 2016
- Records: 940 daily activity entries
- 33 unique users

---

## 🖥️ Tech Stack

- **Backend**: Python + Flask
- **ML**: scikit-learn (RandomForestClassifier)
- **Frontend**: Vanilla HTML/CSS/JS (no framework dependencies)
- **Storage**: CSV-based persistence for new entries
