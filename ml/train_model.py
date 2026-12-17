"""
Weather Prediction System - Model Training & Evaluation Pipeline
College Machine Learning Mini Project
-----------------------------------------------------------------
Workflow:
1. Load dataset (generate synthetic if not present)
2. Clean missing values and remove duplicates
3. Data preprocessing & Feature scaling
4. Train 4 classification algorithms:
   - Decision Tree Classifier
   - Random Forest Classifier
   - Logistic Regression
   - K-Nearest Neighbors
5. Compare performance metrics (Accuracy, Precision, Recall, F1, Confusion Matrix)
6. Select the best performing model
7. Save model, encoder, and metrics using Joblib and JSON
8. Generate publication-ready scientific visualizations using Matplotlib & Seaborn
"""

import os
import sys
import time
import json
import warnings
warnings.filterwarnings('ignore')

# Use non-interactive backend for Matplotlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import numpy as np
import pandas as pd
from scipy import stats
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# Import local preprocessing modules
from preprocessing import (
    NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN,
    WEATHER_CLASSES, WIND_DIRECTIONS,
    generate_synthetic_weather_dataset, clean_dataset, get_preprocessor
)

def train_and_evaluate():
    print("==================================================================")
    print("   WEATHER PREDICTION SYSTEM - MACHINE LEARNING TRAINING PIPELINE  ")
    print("==================================================================")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, 'dataset')
    models_dir = os.path.join(base_dir, 'models')
    viz_dir = os.path.join(base_dir, 'visualizations')
    
    os.makedirs(dataset_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(viz_dir, exist_ok=True)
    
    dataset_path = os.path.join(dataset_dir, 'weather.csv')
    
    # Step 1: Load or Generate Dataset
    if not os.path.exists(dataset_path):
        print("[Step 1] Dataset not found. Generating realistic synthetic weather dataset...")
        df = generate_synthetic_weather_dataset(dataset_path, n_samples=3500)
    else:
        print(f"[Step 1] Loading existing weather dataset from: {dataset_path}")
        df = pd.read_csv(dataset_path)
        
    print(f"         Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")

    # Step 2 & 3: Clean missing values and remove duplicates
    print("[Step 2 & 3] Cleaning missing values and removing duplicate records...")
    df_clean, clean_stats = clean_dataset(df)
    print(f"         Duplicates removed: {clean_stats['duplicates_removed']}")
    print(f"         Missing values imputed: {clean_stats['missing_values_handled']}")
    print(f"         Cleaned Dataset Size: {len(df_clean)} records")

    # Step 4 & 5: Feature Selection & Target Separation
    print("[Step 4 & 5] Selecting features and separating target variable...")
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    X = df_clean[feature_cols]
    y_raw = df_clean[TARGET_COLUMN]

    # Step 6: Encode Target Variable
    print("[Step 6] Encoding categorical target classes...")
    label_encoder = LabelEncoder()
    # Explicitly fit with fixed class order for consistency
    label_encoder.fit(WEATHER_CLASSES)
    y = label_encoder.transform(y_raw)
    
    # Save label encoder
    label_encoder_path = os.path.join(models_dir, 'label_encoder.joblib')
    joblib.dump(label_encoder, label_encoder_path)
    print(f"         Label encoder saved to: {label_encoder_path}")

    # Step 7: Train-Test Split (80% Training, 20% Testing, Stratified)
    print("[Step 7] Splitting dataset into 80% Train and 20% Test (Stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"         Training samples: {len(X_train)} | Testing samples: {len(X_test)}")

    # Step 8: Initialize Models
    models = {
        'Decision Tree': DecisionTreeClassifier(
            criterion='gini',
            max_depth=7,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=120,
            max_depth=9,
            min_samples_split=6,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1
        ),
        'Logistic Regression': LogisticRegression(
            max_iter=1000,
            solver='lbfgs',
            random_state=42
        ),
        'K-Nearest Neighbors': KNeighborsClassifier(
            n_neighbors=7,
            weights='distance',
            metric='minkowski',
            p=2
        )
    }

    # Step 9: Train and Compare Models
    print("\n[Step 8 & 9] Training and comparing classification algorithms...")
    results = {}
    best_model_name = None
    best_f1 = -1.0
    best_pipeline = None

    for name, clf in models.items():
        print(f"\n   >>> Training {name}...")
        start_time = time.time()
        
        # Build full end-to-end pipeline: Preprocessor + Classifier
        pipeline = Pipeline([
            ('preprocessor', get_preprocessor()),
            ('classifier', clf)
        ])
        
        pipeline.fit(X_train, y_train)
        train_time = round(time.time() - start_time, 4)
        
        # Evaluate on test set
        y_pred = pipeline.predict(X_test)
        
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average='weighted', zero_division=0))
        rec = float(recall_score(y_test, y_pred, average='weighted', zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average='weighted', zero_division=0))
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        # Per-class metrics
        class_rep = classification_report(
            y_test, y_pred, target_names=WEATHER_CLASSES, output_dict=True, zero_division=0
        )
        
        results[name] = {
            'accuracy': round(acc * 100, 2),
            'precision': round(prec * 100, 2),
            'recall': round(rec * 100, 2),
            'f1_score': round(f1 * 100, 2),
            'training_time_sec': train_time,
            'confusion_matrix': cm,
            'class_report': class_rep,
            'pipeline': pipeline
        }
        
        print(f"       Accuracy:  {results[name]['accuracy']}%")
        print(f"       Precision: {results[name]['precision']}%")
        print(f"       Recall:    {results[name]['recall']}%")
        print(f"       F1-Score:  {results[name]['f1_score']}%")
        print(f"       Train Time: {train_time}s")
        
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_pipeline = pipeline

    # Step 10: Select Best Model
    print(f"\n[Step 10] Model Selection Result:")
    print(f"         🏆 BEST MODEL: {best_model_name} with F1-Score of {results[best_model_name]['f1_score']}%")

    # Step 11: Save Best Model using Joblib
    best_model_path = os.path.join(models_dir, 'best_weather_model.joblib')
    joblib.dump(best_pipeline, best_model_path)
    print(f"[Step 11] Best model pipeline successfully saved to: {best_model_path}")

    # Export fast inference model parameters (pure NumPy/JSON compatibility)
    params_path = os.path.join(models_dir, 'best_model_params.json')
    export_model_parameters(best_pipeline, best_model_name, label_encoder, params_path)
    print(f"          Fast inference parameters exported to: {params_path}")

    # Save metrics JSON (excluding pipeline objects for serialization)
    serializable_metrics = {
        'best_model': best_model_name,
        'dataset_summary': {
            'total_samples': len(df_clean),
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'features': feature_cols,
            'classes': WEATHER_CLASSES
        },
        'cleaning_stats': clean_stats,
        'models': {
            m: {
                'accuracy': results[m]['accuracy'],
                'precision': results[m]['precision'],
                'recall': results[m]['recall'],
                'f1_score': results[m]['f1_score'],
                'training_time_sec': results[m]['training_time_sec'],
                'confusion_matrix': results[m]['confusion_matrix']
            } for m in results
        }
    }
    
    metrics_path = os.path.join(models_dir, 'model_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(serializable_metrics, f, indent=4)
    print(f"          Model comparison metrics saved to: {metrics_path}")

    # Step 12: Generate Scientific Visualizations (Matplotlib & Seaborn)
    print("[Step 12] Generating publication-quality scientific visualizations...")
    generate_visualizations(df_clean, results, best_model_name, viz_dir)
    print(f"          All charts saved in: {viz_dir}")
    print("\n✅ ML Training Pipeline Completed Successfully!")
    return serializable_metrics

def serialize_tree(tree):
    return {
        'children_left': tree.children_left.tolist(),
        'children_right': tree.children_right.tolist(),
        'feature': tree.feature.tolist(),
        'threshold': tree.threshold.tolist(),
        'value': tree.value.tolist()
    }

def export_model_parameters(pipeline, model_name, label_encoder, filepath):
    preprocessor = pipeline.named_steps['preprocessor']
    scaler = preprocessor.named_transformers_['num']
    ohe = preprocessor.named_transformers_['cat']
    clf = pipeline.named_steps['classifier']

    export_data = {
        'model_name': model_name,
        'classes': list(label_encoder.classes_),
        'numerical_features': NUMERICAL_FEATURES,
        'categorical_features': CATEGORICAL_FEATURES,
        'scaler': {
            'mean': scaler.mean_.tolist(),
            'scale': scaler.scale_.tolist()
        },
        'one_hot_encoder': {
            'categories': [list(c) for c in ohe.categories_]
        }
    }

    if hasattr(clf, 'estimators_'):
        export_data['type'] = 'random_forest'
        export_data['trees'] = [serialize_tree(est.tree_) for est in clf.estimators_]
    elif hasattr(clf, 'tree_'):
        export_data['type'] = 'decision_tree'
        export_data['tree'] = serialize_tree(clf.tree_)
    elif hasattr(clf, 'coef_'):
        export_data['type'] = 'logistic_regression'
        export_data['coef'] = clf.coef_.tolist()
        export_data['intercept'] = clf.intercept_.tolist()
    else:
        export_data['type'] = 'generic'

    with open(filepath, 'w') as f:
        json.dump(export_data, f)

def generate_visualizations(df, results, best_model_name, viz_dir):
    """
    Creates scientific visualizations for the Weather Prediction System.
    """
    sns.set_theme(style='whitegrid', palette='deep')
    plt.rcParams.update({'font.sans-serif': 'Arial', 'font.size': 10})

    # 1. Model Comparison Chart (Accuracy, Precision, Recall, F1)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    models = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    metric_labels = ['Accuracy (%)', 'Precision (%)', 'Recall (%)', 'F1-Score (%)']
    
    x = np.arange(len(models))
    width = 0.18
    
    colors = ['#1e88e5', '#00acc1', '#43a047', '#f4511e']
    for i, metric in enumerate(metrics):
        vals = [results[m][metric] for m in models]
        rects = ax.bar(x + (i - 1.5) * width, vals, width, label=metric_labels[i], color=colors[i], alpha=0.9)
        # Add value labels on bars
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.1f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=7.5, fontweight='bold')

    ax.set_title('Supervised Classification Algorithms Performance Comparison', fontsize=13, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontweight='bold', fontsize=11)
    ax.set_ylim(0, 110)
    ax.set_ylabel('Score (%)', fontsize=11, fontweight='bold')
    ax.legend(loc='lower right', frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'model_comparison.png'))
    plt.close()

    # 2. Confusion Matrix Heatmap for Best Model
    fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
    cm = np.array(results[best_model_name]['confusion_matrix'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=WEATHER_CLASSES, yticklabels=WEATHER_CLASSES,
                annot_kws={'size': 11, 'weight': 'bold'}, ax=ax)
    ax.set_title(f'Confusion Matrix - {best_model_name} (Best Model)', fontsize=12, fontweight='bold', pad=12)
    ax.set_xlabel('Predicted Weather Condition', fontsize=11, fontweight='bold')
    ax.set_ylabel('Actual Weather Condition', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'confusion_matrix.png'))
    plt.close()

    # 3. Weather Condition Distribution
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150)
    counts = df[TARGET_COLUMN].value_counts()
    palette = ['#fbc02d', '#90a4ae', '#42a5f5', '#5c6bc0', '#80cbc4']
    bars = ax.bar(counts.index, counts.values, color=palette, edgecolor='#333333', linewidth=0.8)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h}', xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold')
    ax.set_title('Weather Condition Class Distribution in Dataset', fontsize=12, fontweight='bold', pad=12)
    ax.set_xlabel('Condition', fontsize=11, fontweight='bold')
    ax.set_ylabel('Sample Count', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'weather_distribution.png'))
    plt.close()

    # 4. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=150)
    corr = df[NUMERICAL_FEATURES].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', vmin=-1, vmax=1,
                linewidths=0.5, cbar=True, ax=ax)
    ax.set_title('Meteorological Parameters Correlation Matrix', fontsize=12, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'correlation_heatmap.png'))
    plt.close()

    # 5. Temperature vs Humidity Analysis by Condition
    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=150)
    sns.scatterplot(
        data=df.sample(n=min(1000, len(df)), random_state=42),
        x='Temperature', y='Humidity', hue=TARGET_COLUMN,
        palette={'Sunny': '#f57f17', 'Cloudy': '#78909c', 'Rainy': '#1976d2', 'Stormy': '#311b92', 'Foggy': '#00897b'},
        alpha=0.75, s=45, ax=ax
    )
    ax.set_title('Atmospheric Thermodynamics: Temperature vs. Humidity', fontsize=12, fontweight='bold', pad=12)
    ax.set_xlabel('Temperature (°C)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Relative Humidity (%)', fontsize=11, fontweight='bold')
    ax.legend(title='Condition', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'temp_vs_humidity.png'))
    plt.close()

    # 6. Feature Importances for Best Tree-based Model
    best_pipe = results[best_model_name]['pipeline']
    clf = best_pipe.named_steps['classifier']
    if hasattr(clf, 'feature_importances_'):
        fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
        # Extract feature names after OneHotEncoding
        preprocessor = best_pipe.named_steps['preprocessor']
        cat_encoder = preprocessor.named_transformers_['cat']
        encoded_cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
        all_features = NUMERICAL_FEATURES + encoded_cat_names
        
        importances = clf.feature_importances_
        feat_df = pd.DataFrame({'feature': all_features, 'importance': importances})
        feat_df = feat_df.sort_values('importance', ascending=False).head(10)
        
        sns.barplot(data=feat_df, x='importance', y='feature', palette='viridis', ax=ax)
        ax.set_title(f'Top 10 Feature Importances ({best_model_name})', fontsize=12, fontweight='bold', pad=12)
        ax.set_xlabel('Relative Importance', fontsize=11, fontweight='bold')
        ax.set_ylabel('Feature Name', fontsize=11, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(viz_dir, 'feature_importance.png'))
        plt.close()

if __name__ == '__main__':
    train_and_evaluate()
