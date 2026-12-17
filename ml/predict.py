"""
Weather Prediction System - Real-time ML Prediction Script
College Machine Learning Mini Project
----------------------------------------------------------
Loads the trained Joblib model pipeline and performs inference.
Designed for Node.js child_process invocation with JSON standard output.
"""

import os
import sys
import json
import argparse
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib

from preprocessing import NUMERICAL_FEATURES, CATEGORICAL_FEATURES, WEATHER_CLASSES

def generate_explanation(condition, features, confidence):
    """
    Generates a realistic scientific explanation based on meteorological thermodynamics.
    """
    def _val(k, default):
        v = features.get(k, default)
        if isinstance(v, (list, tuple)) and len(v) > 0:
            return v[0]
        return v

    temp = _val('Temperature', 0)
    hum = _val('Humidity', 0)
    press = _val('Atmospheric_Pressure', 1013)
    wind = _val('Wind_Speed', 0)
    clouds = _val('Cloud_Cover', 0)
    precip = _val('Precipitation', 0)
    vis = _val('Visibility', 10)
    wind_dir = _val('Wind_Direction', 'North')

    conf_pct = round(confidence * 100, 1)

    if condition == 'Sunny':
        return (
            f"Model predicts Sunny ({conf_pct}% confidence). The high atmospheric pressure ({press} hPa) "
            f"creates a stable anticyclonic system with minimal cloud cover ({clouds}%) and low humidity "
            f"({hum}%), providing excellent visibility ({vis} km)."
        )
    elif condition == 'Cloudy':
        return (
            f"Model predicts Cloudy ({conf_pct}% confidence). Atmospheric moisture has accumulated with "
            f"{clouds}% cloud cover and {hum}% humidity. The barometric pressure is neutral ({press} hPa) "
            f"with low precipitation ({precip} mm), preventing immediate heavy downpour."
        )
    elif condition == 'Rainy':
        return (
            f"Model predicts Rainy ({conf_pct}% confidence). Saturated air with {hum}% relative humidity, "
            f"low barometric pressure ({press} hPa), and sustained precipitation ({precip} mm) indicate active condensation "
            f"and frontal precipitation."
        )
    elif condition == 'Stormy':
        return (
            f"Model predicts Stormy ({conf_pct}% confidence). Critical low-pressure system ({press} hPa) coupled "
            f"with gale-force wind speeds ({wind} km/h), high humidity ({hum}%), and intense precipitation ({precip} mm) "
            f"creates severe convective instability."
        )
    elif condition == 'Foggy':
        return (
            f"Model predicts Foggy ({conf_pct}% confidence). Air temperature ({temp}°C) has dropped close to "
            f"dew point with near-saturated humidity ({hum}%). Calm winds ({wind} km/h) allow ground-level water droplets "
            f"to persist, reducing visibility to {vis} km."
        )
    return f"Model predicts {condition} with {conf_pct}% statistical confidence based on current atmospheric parameters."

def get_condition_icon(condition):
    icons = {
        'Sunny': 'sun',
        'Cloudy': 'cloud',
        'Rainy': 'cloud-rain',
        'Stormy': 'cloud-lightning',
        'Foggy': 'cloud-fog'
    }
    return icons.get(condition, 'cloud')

def predict_tree(tree, x):
    node = 0
    while tree['children_left'][node] != -1:
        feat = tree['feature'][node]
        thresh = tree['threshold'][node]
        if x[feat] <= thresh:
            node = tree['children_left'][node]
        else:
            node = tree['children_right'][node]
    vals = np.array(tree['value'][node][0])
    total = np.sum(vals)
    return vals / total if total > 0 else vals

def predict_random_forest(trees, x):
    probs = [predict_tree(t, x) for t in trees]
    return np.mean(probs, axis=0)

def predict(feature_dict):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    params_path = os.path.join(base_dir, 'models', 'best_model_params.json')
    model_path = os.path.join(base_dir, 'models', 'best_weather_model.joblib')
    encoder_path = os.path.join(base_dir, 'models', 'label_encoder.joblib')

    input_data = {
        'Temperature': [float(feature_dict.get('Temperature', 25.0))],
        'Humidity': [float(feature_dict.get('Humidity', 50.0))],
        'Atmospheric_Pressure': [float(feature_dict.get('Atmospheric_Pressure', 1013.2))],
        'Wind_Speed': [float(feature_dict.get('Wind_Speed', 10.0))],
        'Cloud_Cover': [float(feature_dict.get('Cloud_Cover', 20.0))],
        'Precipitation': [float(feature_dict.get('Precipitation', 0.0))],
        'Wind_Direction': [str(feature_dict.get('Wind_Direction', 'North'))],
        'Visibility': [float(feature_dict.get('Visibility', 10.0))]
    }

    # Path 1: Fast inference using exported parameters (instant, <50ms)
    if os.path.exists(params_path):
        with open(params_path, 'r') as f:
            params = json.load(f)

        classes = params['classes']
        num_feats = params['numerical_features']
        cat_feats = params['categorical_features']

        # Scale numerical features
        mean = np.array(params['scaler']['mean'])
        scale = np.array(params['scaler']['scale'])
        raw_num = [float(feature_dict.get(k, 0.0)) for k in num_feats]
        scaled_num = (np.array(raw_num) - mean) / scale

        # One-hot encode categorical features
        cat_encoded = []
        for feat_name, categories in zip(cat_feats, params['one_hot_encoder']['categories']):
            val = str(feature_dict.get(feat_name, 'North'))
            cat_encoded.extend([1.0 if c == val else 0.0 for c in categories])

        x = np.concatenate([scaled_num, np.array(cat_encoded)])

        if params.get('type') == 'random_forest':
            probs = predict_random_forest(params['trees'], x)
        elif params.get('type') == 'decision_tree':
            probs = predict_tree(params['tree'], x)
        elif params.get('type') == 'logistic_regression':
            z = np.dot(params['coef'], x) + np.array(params['intercept'])
            exp_z = np.exp(z - np.max(z))
            probs = exp_z / np.sum(exp_z)
        else:
            probs = np.ones(len(classes)) / len(classes)

        pred_idx = int(np.argmax(probs))
        predicted_class = classes[pred_idx]
        confidence = float(probs[pred_idx])
        probabilities = {cls_name: round(float(p), 4) for cls_name, p in zip(classes, probs)}

        explanation = generate_explanation(predicted_class, input_data, confidence)
        icon = get_condition_icon(predicted_class)

        return {
            'success': True,
            'prediction': predicted_class,
            'confidence': round(confidence * 100, 2),
            'probabilities': probabilities,
            'features': {k: v[0] for k, v in input_data.items()},
            'icon': icon,
            'explanation': explanation
        }

    # Path 2: Fallback to Joblib model pipeline
    if not os.path.exists(model_path) or not os.path.exists(encoder_path):
        return {
            'success': False,
            'error': 'Trained model files not found. Please run train_model.py first to train the machine learning models.'
        }

    # Load model and label encoder
    model_pipeline = joblib.load(model_path)
    label_encoder = joblib.load(encoder_path)
    
    input_df = pd.DataFrame(input_data)

    # Predict class and probabilities
    pred_encoded = model_pipeline.predict(input_df)[0]
    predicted_class = label_encoder.inverse_transform([pred_encoded])[0]

    probabilities = {}
    confidence = 0.85
    
    if hasattr(model_pipeline, 'predict_proba'):
        probs = model_pipeline.predict_proba(input_df)[0]
        classes = label_encoder.classes_
        for cls_name, prob in zip(classes, probs):
            probabilities[cls_name] = round(float(prob), 4)
        confidence = float(np.max(probs))
    else:
        probabilities = {cls: (1.0 if cls == predicted_class else 0.0) for cls in WEATHER_CLASSES}
        confidence = 1.0

    explanation = generate_explanation(predicted_class, input_data, confidence)
    icon = get_condition_icon(predicted_class)

    return {
        'success': True,
        'prediction': predicted_class,
        'confidence': round(confidence * 100, 2),
        'probabilities': probabilities,
        'features': {k: v[0] for k, v in input_data.items()},
        'icon': icon,
        'explanation': explanation
    }

def main():
    parser = argparse.ArgumentParser(description='Weather Condition Predictor')
    parser.add_argument('--json', type=str, help='Input features as JSON string')
    parser.add_argument('--temp', type=float, help='Temperature (deg C)')
    parser.add_argument('--humidity', type=float, help='Humidity percentage')
    parser.add_argument('--pressure', type=float, help='Atmospheric Pressure (hPa)')
    parser.add_argument('--wind_speed', type=float, help='Wind Speed (km/h)')
    parser.add_argument('--cloud_cover', type=float, help='Cloud Cover percentage')
    parser.add_argument('--precipitation', type=float, help='Precipitation (mm)')
    parser.add_argument('--wind_direction', type=str, help='Wind Direction')
    parser.add_argument('--visibility', type=float, help='Visibility (km)')

    args = parser.parse_args()

    # Priority 1: JSON payload
    feature_dict = {}
    if args.json:
        try:
            if args.json == '-' and not sys.stdin.isatty():
                stdin_data = sys.stdin.read().strip()
                feature_dict = json.loads(stdin_data)
            else:
                feature_dict = json.loads(args.json)
        except Exception as e:
            print(json.dumps({'success': False, 'error': f'Invalid JSON input: {str(e)}'}))
            sys.exit(1)

    # Priority 2: Named CLI args override
    if args.temp is not None: feature_dict['Temperature'] = args.temp
    if args.humidity is not None: feature_dict['Humidity'] = args.humidity
    if args.pressure is not None: feature_dict['Atmospheric_Pressure'] = args.pressure
    if args.wind_speed is not None: feature_dict['Wind_Speed'] = args.wind_speed
    if args.cloud_cover is not None: feature_dict['Cloud_Cover'] = args.cloud_cover
    if args.precipitation is not None: feature_dict['Precipitation'] = args.precipitation
    if args.wind_direction is not None: feature_dict['Wind_Direction'] = args.wind_direction
    if args.visibility is not None: feature_dict['Visibility'] = args.visibility

    result = predict(feature_dict)
    print(json.dumps(result))

if __name__ == '__main__':
    main()
