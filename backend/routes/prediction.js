const express = require('express');
const router = express.Router();
const path = require('path');
const fs = require('fs');
const { spawn } = require('child_process');
const { predict: jsPredict } = require('../utils/mlPredictor');

const DEFAULT_LOG_FILE = path.join(__dirname, '..', 'data', 'prediction_history.json');
const LOG_FILE = process.env.VERCEL
    ? '/tmp/prediction_history.json'
    : DEFAULT_LOG_FILE;

// Ensure history file exists
function getHistory() {
    try {
        if (process.env.VERCEL && !fs.existsSync(LOG_FILE) && fs.existsSync(DEFAULT_LOG_FILE)) {
            fs.copyFileSync(DEFAULT_LOG_FILE, LOG_FILE);
        }
        if (!fs.existsSync(path.dirname(LOG_FILE))) {
            fs.mkdirSync(path.dirname(LOG_FILE), { recursive: true });
        }
        if (fs.existsSync(LOG_FILE)) {
            const data = fs.readFileSync(LOG_FILE, 'utf-8');
            return JSON.parse(data);
        }
    } catch (err) {
        console.error('Error reading prediction history:', err);
    }
    return [];
}

function saveHistory(record) {
    try {
        const history = getHistory();
        history.unshift(record); // newest first
        // keep last 100 predictions
        if (history.length > 100) {
            history.length = 100;
        }
        fs.writeFileSync(LOG_FILE, JSON.stringify(history, null, 2), 'utf-8');
    } catch (err) {
        console.error('Error saving prediction history:', err);
    }
}

// Validation helper
function validateInput(body) {
    const errors = [];
    const {
        Temperature,
        Humidity,
        Atmospheric_Pressure,
        Wind_Speed,
        Cloud_Cover,
        Precipitation,
        Wind_Direction,
        Visibility
    } = body;

    const temp = parseFloat(Temperature);
    if (isNaN(temp) || temp < -50 || temp > 65) {
        errors.push('Temperature must be a valid number between -50°C and 65°C.');
    }

    const hum = parseFloat(Humidity);
    if (isNaN(hum) || hum < 0 || hum > 100) {
        errors.push('Humidity must be a percentage between 0% and 100%.');
    }

    const press = parseFloat(Atmospheric_Pressure);
    if (isNaN(press) || press < 850 || press > 1100) {
        errors.push('Atmospheric Pressure must be between 850 and 1100 hPa.');
    }

    const wind = parseFloat(Wind_Speed);
    if (isNaN(wind) || wind < 0 || wind > 200) {
        errors.push('Wind Speed must be a positive number up to 200 km/h.');
    }

    const cloud = parseFloat(Cloud_Cover);
    if (isNaN(cloud) || cloud < 0 || cloud > 100) {
        errors.push('Cloud Cover must be between 0% and 100%.');
    }

    const precip = parseFloat(Precipitation);
    if (isNaN(precip) || precip < 0 || precip > 500) {
        errors.push('Precipitation must be between 0 and 500 mm.');
    }

    const validDirections = ['North', 'North-East', 'East', 'South-East', 'South', 'South-West', 'West', 'North-West'];
    if (!Wind_Direction || !validDirections.includes(Wind_Direction)) {
        errors.push(`Wind Direction must be one of: ${validDirections.join(', ')}.`);
    }

    const vis = parseFloat(Visibility);
    if (isNaN(vis) || vis < 0 || vis > 100) {
        errors.push('Visibility must be between 0 and 100 km.');
    }

    return {
        isValid: errors.length === 0,
        errors,
        sanitizedData: {
            Temperature: temp,
            Humidity: hum,
            Atmospheric_Pressure: press,
            Wind_Speed: wind,
            Cloud_Cover: cloud,
            Precipitation: precip,
            Wind_Direction: Wind_Direction,
            Visibility: vis
        }
    };
}

// Helper to record prediction and respond
function recordAndRespond(res, parsedResult, sanitizedData) {
    const logEntry = {
        id: 'pred_' + Date.now(),
        timestamp: new Date().toISOString(),
        inputs: sanitizedData,
        prediction: parsedResult.prediction,
        confidence: parsedResult.confidence,
        probabilities: parsedResult.probabilities,
        icon: parsedResult.icon,
        explanation: parsedResult.explanation
    };
    saveHistory(logEntry);
    return res.json(parsedResult);
}

// POST /api/predict
router.post('/predict', (req, res) => {
    const validation = validateInput(req.body);
    if (!validation.isValid) {
        return res.status(400).json({
            success: false,
            message: 'Input validation failed.',
            errors: validation.errors
        });
    }

    // On Vercel serverless (no Python ML runtime), use pure-JS Random Forest inference
    if (process.env.VERCEL) {
        try {
            const result = jsPredict(validation.sanitizedData);
            return recordAndRespond(res, result, validation.sanitizedData);
        } catch (err) {
            console.error('JS ML inference failed:', err);
            return res.status(500).json({
                success: false,
                message: 'Machine Learning prediction failed.',
                error: err.message
            });
        }
    }

    const pythonExecutable = process.platform === 'win32' ? 'python' : 'python3';
    const scriptPath = path.join(__dirname, '..', '..', 'ml', 'predict.py');

    const inputJson = JSON.stringify(validation.sanitizedData);

    const pyProcess = spawn(pythonExecutable, [scriptPath, '--json', inputJson]);

    let stdoutData = '';
    let stderrData = '';

    pyProcess.stdout.on('data', (chunk) => {
        stdoutData += chunk.toString();
    });

    pyProcess.stderr.on('data', (chunk) => {
        stderrData += chunk.toString();
    });

    pyProcess.on('error', (err) => {
        console.warn('Python spawn failed, falling back to JS ML inference:', err.message);
        try {
            const result = jsPredict(validation.sanitizedData);
            return recordAndRespond(res, result, validation.sanitizedData);
        } catch (jsErr) {
            return res.status(500).json({
                success: false,
                message: 'Failed to run ML prediction.',
                error: jsErr.message
            });
        }
    });

    pyProcess.on('close', (code) => {
        if (code !== 0) {
            console.warn(`Python script exited with code ${code}, falling back to JS ML inference:`, stderrData);
            try {
                const result = jsPredict(validation.sanitizedData);
                return recordAndRespond(res, result, validation.sanitizedData);
            } catch (jsErr) {
                return res.status(500).json({
                    success: false,
                    message: 'Machine Learning prediction script encountered an error.',
                    stderr: stderrData
                });
            }
        }

        try {
            const parsedResult = JSON.parse(stdoutData.trim());
            if (!parsedResult.success) {
                return res.status(400).json(parsedResult);
            }

            return recordAndRespond(res, parsedResult, validation.sanitizedData);
        } catch (parseError) {
            console.error('Failed to parse Python JSON output:', stdoutData, parseError);
            return res.status(500).json({
                success: false,
                message: 'Failed to parse prediction results from machine learning model.',
                rawOutput: stdoutData
            });
        }
    });
});

// GET /api/model-info
router.get('/model-info', (req, res) => {
    const metricsPath = path.join(__dirname, '..', '..', 'ml', 'models', 'model_metrics.json');
    if (!fs.existsSync(metricsPath)) {
        return res.status(404).json({
            success: false,
            message: 'Model evaluation metrics not found. Train the ML models first using train_model.py.'
        });
    }

    try {
        const metrics = JSON.parse(fs.readFileSync(metricsPath, 'utf-8'));
        return res.json({
            success: true,
            data: metrics
        });
    } catch (err) {
        return res.status(500).json({
            success: false,
            message: 'Failed to read model metrics file.',
            error: err.message
        });
    }
});

// GET /api/stats (for dashboard metrics and live history)
router.get('/stats', (req, res) => {
    const history = getHistory();
    const metricsPath = path.join(__dirname, '..', '..', 'ml', 'models', 'model_metrics.json');
    let modelMetrics = null;

    if (fs.existsSync(metricsPath)) {
        try {
            modelMetrics = JSON.parse(fs.readFileSync(metricsPath, 'utf-8'));
        } catch (e) {}
    }

    // Calculate condition counts
    const conditionCounts = {
        'Sunny': 0,
        'Cloudy': 0,
        'Rainy': 0,
        'Stormy': 0,
        'Foggy': 0
    };

    history.forEach(item => {
        if (conditionCounts[item.prediction] !== undefined) {
            conditionCounts[item.prediction]++;
        }
    });

    let mostFrequent = 'N/A';
    let maxCount = 0;
    for (const [cond, count] of Object.entries(conditionCounts)) {
        if (count > maxCount) {
            maxCount = count;
            mostFrequent = cond;
        }
    }

    res.json({
        success: true,
        totalPredictions: history.length,
        mostFrequentCondition: mostFrequent,
        conditionCounts,
        recentPredictions: history.slice(0, 10),
        modelInfo: modelMetrics ? {
            bestModel: modelMetrics.best_model,
            accuracy: modelMetrics.models[modelMetrics.best_model]?.accuracy,
            precision: modelMetrics.models[modelMetrics.best_model]?.precision,
            recall: modelMetrics.models[modelMetrics.best_model]?.recall,
            f1_score: modelMetrics.models[modelMetrics.best_model]?.f1_score,
            models: modelMetrics.models
        } : null
    });
});

module.exports = router;
