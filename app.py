from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os
import csv
import json
from datetime import datetime
from train_model import create_engagement_label, train_and_save

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'rf_model.pkl')
ENCODER_PATH = os.path.join(BASE_DIR, 'models', 'label_encoder.pkl')
FEATURES_PATH = os.path.join(BASE_DIR, 'models', 'features.pkl')
DATA_PATH = os.path.join(BASE_DIR, 'data', 'dailyActivity.csv')
NEW_DATA_PATH = os.path.join(BASE_DIR, 'data', 'new_entries.csv')

def load_model():
    model = joblib.load(MODEL_PATH)
    le = joblib.load(ENCODER_PATH)
    features = joblib.load(FEATURES_PATH)
    return model, le, features

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        model, le, features = load_model()
        input_df = pd.DataFrame([[float(data[f]) for f in features]], columns=features)
        input_data = input_df
        pred_enc = model.predict(input_data)[0]
        pred_proba = model.predict_proba(input_data)[0]
        label = le.inverse_transform([pred_enc])[0]
        confidence = float(max(pred_proba)) * 100
        proba_dict = {le.inverse_transform([i])[0]: round(float(p)*100, 2) for i, p in enumerate(pred_proba)}
        return jsonify({'success': True, 'prediction': label, 'confidence': round(confidence, 2), 'probabilities': proba_dict})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/save_entry', methods=['POST'])
def save_entry():
    try:
        data = request.get_json()
        model, le, features = load_model()
        input_df = pd.DataFrame([[float(data[f]) for f in features]], columns=features)
        input_data = input_df
        pred_enc = model.predict(input_data)[0]
        label = le.inverse_transform([pred_enc])[0]

        row = {
            'Id': data.get('userId', 'USER_' + datetime.now().strftime('%Y%m%d%H%M%S')),
            'ActivityDate': datetime.now().strftime('%m/%d/%Y'),
            'TotalSteps': data['TotalSteps'],
            'TotalDistance': data['TotalDistance'],
            'TrackerDistance': data['TotalDistance'],
            'LoggedActivitiesDistance': 0,
            'VeryActiveDistance': 0,
            'ModeratelyActiveDistance': 0,
            'LightActiveDistance': 0,
            'SedentaryActiveDistance': 0,
            'VeryActiveMinutes': data['VeryActiveMinutes'],
            'FairlyActiveMinutes': data['FairlyActiveMinutes'],
            'LightlyActiveMinutes': data['LightlyActiveMinutes'],
            'SedentaryMinutes': data['SedentaryMinutes'],
            'Calories': data['Calories'],
            'PredictedEngagement': label,
            'Timestamp': datetime.now().isoformat()
        }

        file_exists = os.path.exists(NEW_DATA_PATH)
        with open(NEW_DATA_PATH, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

        return jsonify({'success': True, 'message': 'Entry saved successfully', 'engagement': label})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/stats', methods=['GET'])
def stats():
    try:
        df = pd.read_csv(DATA_PATH)
        df['EngagementLevel'] = create_engagement_label(df)

        if os.path.exists(NEW_DATA_PATH):
            new_df = pd.read_csv(NEW_DATA_PATH)
            total_new = len(new_df)
            new_eng = new_df['PredictedEngagement'].value_counts().to_dict() if 'PredictedEngagement' in new_df.columns else {}
        else:
            total_new = 0
            new_eng = {}

        engagement_counts = df['EngagementLevel'].value_counts().to_dict()
        avg_steps = round(df['TotalSteps'].mean(), 0)
        avg_calories = round(df['Calories'].mean(), 0)
        avg_active_min = round((df['VeryActiveMinutes'] + df['FairlyActiveMinutes']).mean(), 1)
        avg_sedentary = round(df['SedentaryMinutes'].mean(), 0)

        model, le, features = load_model()
        importances = dict(zip(features, [round(float(v)*100, 2) for v in model.feature_importances_]))

        return jsonify({
            'success': True,
            'total_records': len(df),
            'new_entries': total_new,
            'engagement_distribution': engagement_counts,
            'new_engagement_distribution': new_eng,
            'avg_steps': avg_steps,
            'avg_calories': avg_calories,
            'avg_active_minutes': avg_active_min,
            'avg_sedentary_minutes': avg_sedentary,
            'feature_importances': importances,
            'model_accuracy': 99.47
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/recent_entries', methods=['GET'])
def recent_entries():
    try:
        if not os.path.exists(NEW_DATA_PATH):
            return jsonify({'success': True, 'entries': []})
        df = pd.read_csv(NEW_DATA_PATH)
        entries = df.tail(10).to_dict(orient='records')
        return jsonify({'success': True, 'entries': entries})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/retrain', methods=['POST'])
def retrain():
    try:
        os.chdir(BASE_DIR)
        acc, importances, classes = train_and_save()
        return jsonify({'success': True, 'accuracy': round(acc*100, 2), 'message': 'Model retrained successfully'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

if __name__ == '__main__':
    os.chdir(BASE_DIR)
    app.run(debug=True, port=5000)
