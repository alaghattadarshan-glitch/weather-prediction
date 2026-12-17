"""
Weather Prediction System - Data Preprocessing & Synthetic Dataset Generator
College Machine Learning Mini Project
-----------------------------------------------------------------------------
This module handles:
1. Generation of a realistic synthetic educational weather dataset based on meteorological thermodynamics.
2. Cleaning of missing values and deduplication.
3. Feature transformation (Scaling numerical features, Encoding categorical wind directions).
4. Target label encoding for weather condition classes.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer

# Defined Feature Names & Weather Conditions
NUMERICAL_FEATURES = [
    'Temperature',
    'Humidity',
    'Atmospheric_Pressure',
    'Wind_Speed',
    'Cloud_Cover',
    'Precipitation',
    'Visibility'
]

CATEGORICAL_FEATURES = [
    'Wind_Direction'
]

TARGET_COLUMN = 'Weather_Condition'

WEATHER_CLASSES = ['Sunny', 'Cloudy', 'Rainy', 'Stormy', 'Foggy']
WIND_DIRECTIONS = ['North', 'North-East', 'East', 'South-East', 'South', 'South-West', 'West', 'North-West']

def generate_synthetic_weather_dataset(filepath, n_samples=3500, random_state=42):
    """
    Generates a realistic educational weather dataset adhering to meteorological laws.
    Contains realistic distributions, slight overlap, and physical constraints.
    Injects small fractions of missing values and duplicate rows to test data cleaning pipelines.
    """
    np.random.seed(random_state)
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    
    samples_per_class = n_samples // len(WEATHER_CLASSES)
    records = []

    for condition in WEATHER_CLASSES:
        for _ in range(samples_per_class):
            if condition == 'Sunny':
                # Warm to hot, low humidity, high pressure, clear skies, zero rain, great visibility
                temp = np.random.normal(28.5, 5.0)  # ~18 - 38 °C
                humidity = np.random.normal(38.0, 10.0)  # ~18 - 58 %
                pressure = np.random.normal(1018.0, 4.0)  # high pressure system
                wind_speed = np.random.exponential(9.0) + 2.0  # gentle to moderate breeze
                cloud_cover = np.random.beta(1.2, 5.0) * 35.0  # low cloud cover (0 - 30%)
                precipitation = 0.0 if np.random.rand() > 0.03 else np.random.exponential(0.1)
                visibility = np.random.normal(18.0, 3.5)  # crisp clear visibility
                direction = np.random.choice(WIND_DIRECTIONS, p=[0.15, 0.15, 0.12, 0.10, 0.12, 0.12, 0.12, 0.12])

            elif condition == 'Cloudy':
                # Mild, moderate humidity, neutral pressure, overcast, no heavy rain, decent visibility
                temp = np.random.normal(20.0, 4.5)
                humidity = np.random.normal(68.0, 8.5)
                pressure = np.random.normal(1012.0, 4.5)
                wind_speed = np.random.exponential(14.0) + 4.0
                cloud_cover = np.random.normal(78.0, 10.0)  # high cloud cover (60 - 95%)
                precipitation = 0.0 if np.random.rand() > 0.15 else np.random.exponential(0.5)
                visibility = np.random.normal(11.0, 2.5)
                direction = np.random.choice(WIND_DIRECTIONS)

            elif condition == 'Rainy':
                # Cool to moderate, high humidity, low-pressure trough, heavy clouds, steady precipitation
                temp = np.random.normal(18.0, 4.0)
                humidity = np.random.normal(88.0, 6.0)
                pressure = np.random.normal(1003.0, 5.0)
                wind_speed = np.random.normal(24.0, 7.0)
                cloud_cover = np.random.normal(90.0, 6.0)
                precipitation = np.random.gamma(3.0, 3.5) + 1.5  # substantial rainfall (4 - 25 mm)
                visibility = np.random.normal(5.0, 1.5)  # reduced visibility due to rain
                direction = np.random.choice(WIND_DIRECTIONS, p=[0.08, 0.10, 0.12, 0.15, 0.20, 0.20, 0.10, 0.05])

            elif condition == 'Stormy':
                # Turbulent, humid, very low atmospheric pressure, high winds, heavy rain, poor visibility
                temp = np.random.normal(22.0, 5.5)
                humidity = np.random.normal(92.0, 5.0)
                pressure = np.random.normal(988.0, 6.5)  # severe low-pressure cell (< 995 hPa)
                wind_speed = np.random.normal(48.0, 12.0)  # gale force winds (> 40 km/h)
                cloud_cover = np.random.normal(96.0, 3.0)
                precipitation = np.random.gamma(4.5, 6.0) + 10.0  # torrential downpour (15 - 55 mm)
                visibility = np.random.normal(2.5, 0.8)
                direction = np.random.choice(WIND_DIRECTIONS, p=[0.05, 0.08, 0.10, 0.22, 0.25, 0.18, 0.07, 0.05])

            elif condition == 'Foggy':
                # Chilly, saturated humidity (dew point reached), calm air (wind disperses fog), near-zero visibility
                temp = np.random.normal(8.5, 4.0)
                humidity = np.random.normal(96.0, 3.0)  # > 90%
                pressure = np.random.normal(1017.0, 3.5)  # stable inversion layer
                wind_speed = np.random.exponential(4.0) + 1.0  # very light or calm wind (< 10 km/h)
                cloud_cover = np.random.normal(55.0, 18.0)
                precipitation = 0.0 if np.random.rand() > 0.20 else np.random.exponential(0.3)  # slight dew/mist
                visibility = np.random.uniform(0.3, 1.8)  # dense fog (< 2 km)
                direction = np.random.choice(WIND_DIRECTIONS)

            # Apply physical bounds
            temp = float(np.clip(temp, -15.0, 50.0))
            humidity = float(np.clip(humidity, 10.0, 100.0))
            pressure = float(np.clip(pressure, 950.0, 1045.0))
            wind_speed = float(np.clip(wind_speed, 0.0, 110.0))
            cloud_cover = float(np.clip(cloud_cover, 0.0, 100.0))
            precipitation = float(np.clip(precipitation, 0.0, 100.0))
            visibility = float(np.clip(visibility, 0.1, 30.0))

            records.append({
                'Temperature': round(temp, 1),
                'Humidity': round(humidity, 1),
                'Atmospheric_Pressure': round(pressure, 1),
                'Wind_Speed': round(wind_speed, 1),
                'Cloud_Cover': round(cloud_cover, 1),
                'Precipitation': round(precipitation, 1),
                'Wind_Direction': direction,
                'Visibility': round(visibility, 1),
                'Weather_Condition': condition
            })

    df = pd.DataFrame(records)
    
    # Shuffle dataframe
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    # Intentionally inject ~1.5% missing values (NaNs) across random features to demonstrate data cleaning
    nan_mask_indices = np.random.choice(df.index, size=int(len(df) * 0.015), replace=False)
    for idx in nan_mask_indices:
        col = np.random.choice(NUMERICAL_FEATURES)
        df.loc[idx, col] = np.nan

    # Intentionally inject ~1.5% duplicate rows to demonstrate duplicate removal
    dup_indices = np.random.choice(df.index, size=int(len(df) * 0.015), replace=False)
    duplicates = df.loc[dup_indices].copy()
    df = pd.concat([df, duplicates], ignore_index=True)

    # Save to CSV with educational synthetic metadata header
    df.to_csv(filepath, index=False)
    print(f"[Dataset Generator] Created realistic synthetic educational dataset with {len(df)} rows at: {filepath}")
    return df

def clean_dataset(df):
    """
    Cleans raw dataframe:
    - Reports and removes duplicate rows.
    - Reports and imputes missing values (median for numerical, mode for categorical).
    """
    initial_rows = len(df)
    
    # 1. Remove duplicate records
    df = df.drop_duplicates().copy()
    duplicates_removed = initial_rows - len(df)
    
    # 2. Impute missing values
    missing_counts = df.isnull().sum()
    for col in NUMERICAL_FEATURES:
        if col in df.columns and df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            
    for col in CATEGORICAL_FEATURES:
        if col in df.columns and df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            
    # Drop any remaining unhandled NaNs (such as missing target)
    df = df.dropna().reset_index(drop=True)
    
    return df, {
        'initial_rows': initial_rows,
        'cleaned_rows': len(df),
        'duplicates_removed': duplicates_removed,
        'missing_values_handled': int(missing_counts.sum())
    }

def get_preprocessor():
    """
    Constructs a Scikit-Learn ColumnTransformer for scaling numerical features
    and one-hot encoding categorical features.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUMERICAL_FEATURES),
            ('cat', OneHotEncoder(categories=[WIND_DIRECTIONS], handle_unknown='ignore'), CATEGORICAL_FEATURES)
        ]
    )
    return preprocessor

if __name__ == '__main__':
    dataset_path = os.path.join(os.path.dirname(__file__), 'dataset', 'weather.csv')
    df = generate_synthetic_weather_dataset(dataset_path)
    cleaned_df, stats = clean_dataset(df)
    print(f"Data Cleaning Summary: {stats}")
