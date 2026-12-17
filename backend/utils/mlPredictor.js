/**
 * Pure JavaScript ML Inference Engine
 * Reads exported Scikit-Learn model parameters from ml/models/best_model_params.json
 * so inference runs natively in Node.js (e.g. on Vercel Serverless Functions)
 * without requiring a Python runtime.
 */

const fs = require('fs');
const path = require('path');

let cachedParams = null;

function loadModelParams() {
    if (cachedParams) {
        return cachedParams;
    }
    const paramsPath = path.join(__dirname, '..', '..', 'ml', 'models', 'best_model_params.json');
    const raw = fs.readFileSync(paramsPath, 'utf-8');
    cachedParams = JSON.parse(raw);
    return cachedParams;
}

function getConditionIcon(condition) {
    const icons = {
        Sunny: 'sun',
        Cloudy: 'cloud',
        Rainy: 'cloud-rain',
        Stormy: 'cloud-lightning',
        Foggy: 'cloud-fog'
    };
    return icons[condition] || 'cloud';
}

function generateExplanation(condition, features, confidence) {
    const temp = features.Temperature ?? 0;
    const hum = features.Humidity ?? 0;
    const press = features.Atmospheric_Pressure ?? 1013;
    const wind = features.Wind_Speed ?? 0;
    const clouds = features.Cloud_Cover ?? 0;
    const precip = features.Precipitation ?? 0;
    const vis = features.Visibility ?? 10;

    const confPct = (confidence * 100).toFixed(1);

    if (condition === 'Sunny') {
        return (
            `Model predicts Sunny (${confPct}% confidence). The high atmospheric pressure (${press} hPa) ` +
            `creates a stable anticyclonic system with minimal cloud cover (${clouds}%) and low humidity ` +
            `(${hum}%), providing excellent visibility (${vis} km).`
        );
    }
    if (condition === 'Cloudy') {
        return (
            `Model predicts Cloudy (${confPct}% confidence). Atmospheric moisture has accumulated with ` +
            `${clouds}% cloud cover and ${hum}% humidity. The barometric pressure is neutral (${press} hPa) ` +
            `with low precipitation (${precip} mm), preventing immediate heavy downpour.`
        );
    }
    if (condition === 'Rainy') {
        return (
            `Model predicts Rainy (${confPct}% confidence). Saturated air with ${hum}% relative humidity, ` +
            `low barometric pressure (${press} hPa), and sustained precipitation (${precip} mm) indicate active condensation ` +
            `and frontal precipitation.`
        );
    }
    if (condition === 'Stormy') {
        return (
            `Model predicts Stormy (${confPct}% confidence). Critical low-pressure system (${press} hPa) coupled ` +
            `with gale-force wind speeds (${wind} km/h), high humidity (${hum}%), and intense precipitation (${precip} mm) ` +
            `creates severe convective instability.`
        );
    }
    if (condition === 'Foggy') {
        return (
            `Model predicts Foggy (${confPct}% confidence). Air temperature (${temp}°C) has dropped close to ` +
            `dew point with near-saturated humidity (${hum}%). Calm winds (${wind} km/h) allow ground-level water droplets ` +
            `to persist, reducing visibility to ${vis} km.`
        );
    }
    return `Model predicts ${condition} with ${confPct}% statistical confidence based on current atmospheric parameters.`;
}

function predictTree(tree, x) {
    let node = 0;
    while (tree.children_left[node] !== -1) {
        const feat = tree.feature[node];
        const thresh = tree.threshold[node];
        if (x[feat] <= thresh) {
            node = tree.children_left[node];
        } else {
            node = tree.children_right[node];
        }
    }
    const vals = tree.value[node][0];
    const total = vals.reduce((acc, v) => acc + v, 0);
    return total > 0 ? vals.map(v => v / total) : vals;
}

function predictRandomForest(trees, x, numClasses) {
    const sums = new Array(numClasses).fill(0);
    for (const tree of trees) {
        const probs = predictTree(tree, x);
        for (let i = 0; i < numClasses; i++) {
            sums[i] += probs[i];
        }
    }
    return sums.map(s => s / trees.length);
}

function predict(featureDict) {
    const params = loadModelParams();
    const classes = params.classes;
    const numFeats = params.numerical_features;
    const catFeats = params.categorical_features;

    // Scale numerical features
    const mean = params.scaler.mean;
    const scale = params.scaler.scale;
    const scaledNum = numFeats.map((feat, idx) => {
        const val = parseFloat(featureDict[feat] ?? 0);
        return (val - mean[idx]) / scale[idx];
    });

    // One-hot encode categorical features
    const catEncoded = [];
    catFeats.forEach((featName, idx) => {
        const val = String(featureDict[featName] ?? 'North');
        const categories = params.one_hot_encoder.categories[idx];
        for (const c of categories) {
            catEncoded.push(c === val ? 1.0 : 0.0);
        }
    });

    const x = scaledNum.concat(catEncoded);

    let probs;
    if (params.type === 'random_forest') {
        probs = predictRandomForest(params.trees, x, classes.length);
    } else if (params.type === 'decision_tree') {
        probs = predictTree(params.tree, x);
    } else if (params.type === 'logistic_regression') {
        const logits = params.coef.map((row, i) => {
            let z = params.intercept[i];
            for (let j = 0; j < x.length; j++) {
                z += row[j] * x[j];
            }
            return z;
        });
        const maxLogit = Math.max(...logits);
        const exps = logits.map(z => Math.exp(z - maxLogit));
        const sumExp = exps.reduce((a, b) => a + b, 0);
        probs = exps.map(e => e / sumExp);
    } else {
        probs = new Array(classes.length).fill(1 / classes.length);
    }

    let predIdx = 0;
    for (let i = 1; i < probs.length; i++) {
        if (probs[i] > probs[predIdx]) {
            predIdx = i;
        }
    }

    const predictedClass = classes[predIdx];
    const confidence = probs[predIdx];
    const probabilities = {};
    classes.forEach((clsName, idx) => {
        probabilities[clsName] = Math.round(probs[idx] * 10000) / 10000;
    });

    return {
        success: true,
        prediction: predictedClass,
        confidence: Math.round(confidence * 1000) / 10,
        probabilities,
        features: featureDict,
        icon: getConditionIcon(predictedClass),
        explanation: generateExplanation(predictedClass, featureDict, confidence)
    };
}

module.exports = { predict };
