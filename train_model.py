import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

def create_engagement_label(df):
    total_active = df['VeryActiveMinutes'] + df['FairlyActiveMinutes'] + df['LightlyActiveMinutes']
    steps = df['TotalSteps']
    conditions = [
        (steps >= 10000) | (total_active >= 60),
        (steps >= 5000) | (total_active >= 30),
    ]
    labels = ['High', 'Medium']
    return np.select(conditions, labels, default='Low')

def train_and_save():
    df = pd.read_csv('data/dailyActivity.csv')
    df['EngagementLevel'] = create_engagement_label(df)

    features = [
        'TotalSteps', 'TotalDistance', 'VeryActiveMinutes',
        'FairlyActiveMinutes', 'LightlyActiveMinutes', 'SedentaryMinutes', 'Calories'
    ]
    X = df[features]
    y = df['EngagementLevel']

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=le.classes_)

    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/rf_model.pkl')
    joblib.dump(le, 'models/label_encoder.pkl')
    joblib.dump(features, 'models/features.pkl')

    print(f"Accuracy: {acc:.4f}")
    print(report)

    # Save feature importances
    importances = dict(zip(features, model.feature_importances_.tolist()))
    return acc, importances, le.classes_.tolist()

if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    acc, imp, classes = train_and_save()
    print("Model saved.")
