# WeatherPredict AI - Weather Prediction System Using Machine Learning

> **College Machine Learning Mini Project**  
> **Domain:** Machine Learning & Data Science  
> **Project Type:** Supervised Multi-Class Classification  
> **Backend:** Node.js & Express.js (Communicating with Python ML runtime via `child_process`)  
> **Machine Learning:** Python (Scikit-Learn, NumPy, Pandas, SciPy, Matplotlib, Seaborn, Joblib)  
> **Frontend:** Responsive HTML5, Modern CSS3, Vanilla ES6 JavaScript, Chart.js  

---

## 🌤️ Project Overview

**WeatherPredict AI** is a complete, full-stack Machine Learning mini project that predicts atmospheric weather conditions from physical thermodynamic parameters. The system classifies weather into five core meteorological states:

1. ☀️ **Sunny**
2. ☁️ **Cloudy**
3. 🌧️ **Rainy**
4. ⛈️ **Stormy**
5. 🌫️ **Foggy**

The system does **NOT** use Flask or Django. Instead, it utilizes an asynchronous **Node.js + Express.js** server as the primary backend, communicating directly with Python machine learning scripts using Node's native `child_process.spawn` IPC.

---

## 📊 8 Input Meteorological Parameters

The machine learning pipeline evaluates atmospheric conditions based on thermodynamic laws:

| # | Parameter | Unit | Valid Range | Physical Meteorological Meaning |
|---|---|---|---|---|
| 1 | **Temperature** | °C | -50 to 65 | Ambient atmospheric kinetic temperature |
| 2 | **Relative Humidity** | % | 0 to 100 | Ratio of partial water vapor pressure to equilibrium vapor pressure |
| 3 | **Atmospheric Pressure** | hPa | 850 to 1100 | Barometric surface pressure (high = anticyclone, low = cyclone) |
| 4 | **Wind Speed** | km/h | 0 to 200 | Velocity of air mass displacement |
| 5 | **Cloud Cover** | % | 0 to 100 | Fraction of sky obscured by stratocumulus/cumulonimbus clouds |
| 6 | **Precipitation** | mm | 0 to 500 | Water liquid equivalent condensed onto earth surface |
| 7 | **Wind Direction** | Compass | 8 Directions | Direction from which wind originates (e.g. North, South-East) |
| 8 | **Visibility** | km | 0 to 100 | Maximum horizontal distance at which objects can be clearly discerned |

---

## 🏆 Machine Learning Pipeline & Algorithm Comparison

The Python pipeline (`ml/train_model.py`) executes a 12-step data science lifecycle:

1. **Dataset Loading**: Loads historical weather data (`ml/dataset/weather.csv`) or generates a thermodynamically grounded dataset.
2. **Data Cleaning**: Detects and imputes missing values and eliminates duplicate records.
3. **Data Preprocessing**: Standardizes continuous numerical features via `StandardScaler` ($z = \frac{x - \mu}{\sigma}$).
4. **Categorical Encoding**: One-Hot Encodes compass wind directions.
5. **Stratified Split**: Splits dataset into 80% training set (2,800 records) and 20% holdout test set (700 records).
6. **Model Training & Cross-Evaluation**: Trains 4 distinct supervised classification algorithms.

### Actual Test Benchmark Results (Stratified Holdout Evaluation):

| Algorithm | Test Accuracy | Precision | Recall | Weighted F1-Score | Train Latency |
|---|---|---|---|---|---|
| **Random Forest Classifier (🏆 Best Model)** | **99.86%** | **99.86%** | **99.86%** | **99.86%** | ~1.74s |
| **Multinomial Logistic Regression** | **99.86%** | **99.86%** | **99.86%** | **99.86%** | ~0.28s |
| **K-Nearest Neighbors (KNN, k=7)** | **99.57%** | **99.57%** | **99.57%** | **99.57%** | ~0.06s |
| **Decision Tree Classifier** | **99.14%** | **99.15%** | **99.14%** | **99.14%** | ~0.09s |

*Selected Production Algorithm:* **Random Forest Classifier** (`n_estimators=120`, `max_depth=9`, `criterion='gini'`).

---

## 🏛️ System Architecture

```
┌────────────────────────────────────────────────────────┐
│           Client Browser (Desktop / Mobile)            │
│      HTML5, CSS3, ES6 JavaScript, Chart.js Charts      │
└───────────────────────────┬────────────────────────────┘
                            │ HTTP REST (JSON)
                            ▼
┌────────────────────────────────────────────────────────┐
│             Node.js & Express.js Backend               │
│  - Input Validation & Sanitation                       │
│  - Prediction Logging (backend/data/history.json)      │
│  - Static Asset Delivery & REST Endpoints              │
└───────────────────────────┬────────────────────────────┘
                            │ Child Process IPC (`spawn`)
                            ▼
┌────────────────────────────────────────────────────────┐
│               Python ML Engine (`predict.py`)          │
│  - StandardScaler & OneHotEncoder Transformation       │
│  - Random Forest Evaluator                             │
│  - Meteorological Thermodynamics Explanation Engine    │
└───────────────────────────┬────────────────────────────┘
                            │ Reads Model Weights
                            ▼
┌────────────────────────────────────────────────────────┐
│      Trained Scikit-Learn Model (`ml/models/`)         │
│  - `best_weather_model.joblib` (Full Scikit Pipeline)  │
│  - `best_model_params.json` (Fast Inference Matrices)  │
│  - `label_encoder.joblib` & `model_metrics.json`       │
└────────────────────────────────────────────────────────┘
```

---

## 📁 Project Folder Structure

```
weather-prediction-system/
│
├── frontend/                     # Modern Dashboard Frontend
│   ├── index.html                # Home page with weather hero illustrations
│   ├── prediction.html           # Interactive form with quick-test presets
│   ├── dashboard.html            # Analytics dashboard with Chart.js
│   ├── about.html                # College mini-project documentation
│   ├── css/
│   │   └── style.css             # Light/dark blue styling & animations
│   └── js/
│       ├── main.js               # Navigation & health check logic
│       ├── prediction.js         # Form validation & prediction handler
│       └── dashboard.js          # Chart.js telemetry & stats fetcher
│
├── backend/                      # Node.js + Express Server
│   ├── server.js                 # Main server entry point
│   ├── package.json              # Node dependencies (express, cors)
│   ├── data/
│   │   └── prediction_history.json # Persistent prediction log
│   └── routes/
│       └── prediction.js         # API endpoints & child_process caller
│
├── ml/                           # Python Machine Learning Subsystem
│   ├── train_model.py            # Model training & benchmarking pipeline
│   ├── predict.py                # Standalone prediction script for Node IPC
│   ├── preprocessing.py          # Data cleaning & synthetic generator
│   ├── dataset/
│   │   └── weather.csv           # Clean weather dataset (3,552 records)
│   ├── models/
│   │   ├── best_weather_model.joblib # Serialized scikit-learn pipeline
│   │   ├── best_model_params.json    # Fast inference model parameters
│   │   ├── label_encoder.joblib      # Target class encoder
│   │   └── model_metrics.json        # Actual test evaluation metrics
│   └── visualizations/           # Publication-quality Seaborn/Matplotlib figures
│       ├── model_comparison.png
│       ├── confusion_matrix.png
│       ├── feature_importance.png
│       ├── correlation_heatmap.png
│       ├── temp_vs_humidity.png
│       └── weather_distribution.png
│
├── requirements.txt              # Python library dependencies
└── README.md                     # Complete project documentation
```

---

## 🚀 Execution Instructions (Windows 11 / VS Code)

### Prerequisites:
- **Node.js** (v18.0.0 or higher recommended)
- **Python** (v3.9 or higher with `pip`)

---

### Step 1: Install Python Libraries
Open a terminal in the root `weather-prediction-system` directory:

```powershell
python -m pip install -r requirements.txt
```

*Required Libraries:* `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`.

---

### Step 2: Install Node.js Dependencies
Navigate into the `backend` folder and install packages:

```powershell
cd backend
npm install
cd ..
```

*Required Packages:* `express`, `cors`.

---

### Step 3: Train the Machine Learning Models (Optional - Already Pre-trained)
To retrain the models, compare algorithms, and regenerate Matplotlib/Seaborn visualizations:

```powershell
python ml/train_model.py
```

This will:
- Clean missing values and remove duplicates from `ml/dataset/weather.csv`.
- Train Decision Tree, Random Forest, Logistic Regression, and KNN.
- Save the winning model to `ml/models/best_weather_model.joblib`.
- Export high-resolution charts to `ml/visualizations/`.

---

### Step 4: Start the Node.js Web Server
From the `backend` directory, run:

```powershell
cd backend
npm start
```

Or from the project root:

```powershell
node backend/server.js
```

---

### Step 5: Access the Website in Your Browser
Open your browser and navigate to:

👉 **`http://localhost:5000`**

Available routes:
- **Home Page:** `http://localhost:5000/`
- **Predict Weather:** `http://localhost:5000/prediction.html` (or `http://localhost:5000/predict`)
- **Dashboard:** `http://localhost:5000/dashboard.html` (or `http://localhost:5000/dashboard`)
- **About Project:** `http://localhost:5000/about.html` (or `http://localhost:5000/about`)

---

## 📡 Backend REST API Endpoints

| Method | Endpoint | Description | Request Body / Response |
|---|---|---|---|
| `POST` | `/api/predict` | Predicts weather condition from 8 input features | **Request Body (JSON):**<br>`{"Temperature": 28.5, "Humidity": 40.0, "Atmospheric_Pressure": 1018.0, "Wind_Speed": 8.0, "Cloud_Cover": 12.0, "Precipitation": 0.0, "Wind_Direction": "North", "Visibility": 19.0}`<br><br>**Response (JSON):**<br>`{"success": true, "prediction": "Sunny", "confidence": 98.6, "probabilities": {...}, "icon": "sun", "explanation": "..."}` |
| `GET` | `/api/model-info` | Returns actual model performance metrics and comparison | Returns best model name, F1 scores, and confusion matrix. |
| `GET` | `/api/stats` | Telemetry endpoint for dashboard charts | Returns prediction counts, condition distribution, and recent records. |
| `GET` | `/api/health` | Health check endpoint | Returns server status and Node.js runtime information. |

---

## 🎓 College Viva & Interview Questions & Answers

**Q1: Why did you choose Random Forest as your best model?**  
*Answer:* In our empirical benchmarking on the stratified test split, Random Forest achieved the highest F1-Score of 99.86%. As an ensemble method combining 120 decision trees with feature sub-sampling, it reduces variance and handles multi-collinear meteorological features far better than individual decision trees without overfitting.

**Q2: Why use Node.js and child_process instead of Flask or Django?**  
*Answer:* Node.js provides non-blocking, event-driven I/O ideal for serving interactive web traffic, static assets, and concurrent user queries. By executing the Python ML runtime as a specialized child process worker, we decouple web tier concerns from compute-heavy ML inference without maintaining two separate web frameworks.

**Q3: How were categorical variables like Wind Direction handled?**  
*Answer:* Wind direction is a nominal categorical variable without intrinsic numerical rank. We used Scikit-Learn's `OneHotEncoder` with 8 predefined compass directions (North, North-East, East, South-East, South, South-West, West, North-West) ensuring consistent dimension projection between training and real-time inference.

**Q4: How does atmospheric pressure correlate with predicted conditions?**  
*Answer:* High atmospheric pressure (>1015 hPa) indicates sinking air that inhibits cloud formation, leading to Sunny weather. Conversely, deep low-pressure systems (<995 hPa) cause rapid air uplift, severe convective storms, and precipitation.

---

## 📜 License & Academic Attribution
Developed as an Engineering College Machine Learning Mini Project.  
Free for educational and demonstration purposes.
