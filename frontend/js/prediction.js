/**
 * WeatherPredict AI - Prediction Logic
 * College Machine Learning Mini Project
 */

document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('predictionForm');
    const submitBtn = document.getElementById('submitBtn');
    const btnSpinner = document.getElementById('btnSpinner');
    const btnText = document.getElementById('btnText');
    const placeholderView = document.getElementById('placeholderView');
    const resultView = document.getElementById('resultView');

    // Preset configurations
    const PRESETS = {
        sunny: {
            Temperature: 31.0,
            Humidity: 34.0,
            Atmospheric_Pressure: 1019.5,
            Wind_Speed: 8.5,
            Cloud_Cover: 10.0,
            Precipitation: 0.0,
            Wind_Direction: 'North',
            Visibility: 20.0
        },
        cloudy: {
            Temperature: 20.0,
            Humidity: 70.0,
            Atmospheric_Pressure: 1012.0,
            Wind_Speed: 15.0,
            Cloud_Cover: 80.0,
            Precipitation: 0.1,
            Wind_Direction: 'West',
            Visibility: 11.5
        },
        rainy: {
            Temperature: 17.5,
            Humidity: 90.0,
            Atmospheric_Pressure: 1003.5,
            Wind_Speed: 24.0,
            Cloud_Cover: 92.0,
            Precipitation: 14.5,
            Wind_Direction: 'South-East',
            Visibility: 4.5
        },
        stormy: {
            Temperature: 22.0,
            Humidity: 95.0,
            Atmospheric_Pressure: 986.0,
            Wind_Speed: 54.0,
            Cloud_Cover: 98.0,
            Precipitation: 42.0,
            Wind_Direction: 'South',
            Visibility: 1.8
        },
        foggy: {
            Temperature: 7.5,
            Humidity: 97.5,
            Atmospheric_Pressure: 1018.0,
            Wind_Speed: 3.5,
            Cloud_Cover: 45.0,
            Precipitation: 0.0,
            Wind_Direction: 'North-West',
            Visibility: 0.8
        }
    };

    // Preset click listeners
    const presetButtons = document.querySelectorAll('.btn-preset');
    presetButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            const presetKey = btn.getAttribute('data-preset');
            const data = PRESETS[presetKey];
            if (!data) return;

            document.getElementById('temperature').value = data.Temperature;
            document.getElementById('humidity').value = data.Humidity;
            document.getElementById('pressure').value = data.Atmospheric_Pressure;
            document.getElementById('windSpeed').value = data.Wind_Speed;
            document.getElementById('cloudCover').value = data.Cloud_Cover;
            document.getElementById('precipitation').value = data.Precipitation;
            document.getElementById('windDirection').value = data.Wind_Direction;
            document.getElementById('visibility').value = data.Visibility;

            clearAllErrors();
        });
    });

    // Form submission
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        clearAllErrors();

        const formData = {
            Temperature: parseFloat(document.getElementById('temperature').value),
            Humidity: parseFloat(document.getElementById('humidity').value),
            Atmospheric_Pressure: parseFloat(document.getElementById('pressure').value),
            Wind_Speed: parseFloat(document.getElementById('windSpeed').value),
            Cloud_Cover: parseFloat(document.getElementById('cloudCover').value),
            Precipitation: parseFloat(document.getElementById('precipitation').value),
            Wind_Direction: document.getElementById('windDirection').value,
            Visibility: parseFloat(document.getElementById('visibility').value)
        };

        if (!validateForm(formData)) {
            return;
        }

        // Set Loading State
        setLoading(true);

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(formData)
            });

            const result = await response.json();

            if (!response.ok || !result.success) {
                throw new Error(result.message || result.error || 'Server prediction failed.');
            }

            renderPrediction(result);
        } catch (err) {
            console.error('Prediction request error:', err);
            alert(`Prediction Error: ${err.message}\nMake sure the backend server is running and the ML pipeline has trained the model.`);
        } finally {
            setLoading(false);
        }
    });

    function validateForm(data) {
        let isValid = true;

        if (isNaN(data.Temperature) || data.Temperature < -50 || data.Temperature > 65) {
            showError('temperature', 'err-temperature');
            isValid = false;
        }
        if (isNaN(data.Humidity) || data.Humidity < 0 || data.Humidity > 100) {
            showError('humidity', 'err-humidity');
            isValid = false;
        }
        if (isNaN(data.Atmospheric_Pressure) || data.Atmospheric_Pressure < 850 || data.Atmospheric_Pressure > 1100) {
            showError('pressure', 'err-pressure');
            isValid = false;
        }
        if (isNaN(data.Wind_Speed) || data.Wind_Speed < 0 || data.Wind_Speed > 200) {
            showError('windSpeed', 'err-windSpeed');
            isValid = false;
        }
        if (isNaN(data.Cloud_Cover) || data.Cloud_Cover < 0 || data.Cloud_Cover > 100) {
            showError('cloudCover', 'err-cloudCover');
            isValid = false;
        }
        if (isNaN(data.Precipitation) || data.Precipitation < 0 || data.Precipitation > 500) {
            showError('precipitation', 'err-precipitation');
            isValid = false;
        }
        if (!data.Wind_Direction) {
            showError('windDirection', 'err-windDirection');
            isValid = false;
        }
        if (isNaN(data.Visibility) || data.Visibility < 0 || data.Visibility > 100) {
            showError('visibility', 'err-visibility');
            isValid = false;
        }

        return isValid;
    }

    function showError(inputId, errSpanId) {
        const input = document.getElementById(inputId);
        const errSpan = document.getElementById(errSpanId);
        if (input) input.classList.add('error');
        if (errSpan) errSpan.classList.add('visible');
    }

    function clearAllErrors() {
        document.querySelectorAll('.input-control').forEach(el => el.classList.remove('error'));
        document.querySelectorAll('.error-text').forEach(el => el.classList.remove('visible'));
    }

    function setLoading(isLoading) {
        if (isLoading) {
            submitBtn.disabled = true;
            btnSpinner.style.display = 'inline-block';
            btnText.innerHTML = 'Computing ML Inference...';
        } else {
            submitBtn.disabled = false;
            btnSpinner.style.display = 'none';
            btnText.innerHTML = '<i class="fa-solid fa-cloud-bolt"></i> Predict Weather Condition';
        }
    }

    function renderPrediction(data) {
        placeholderView.style.display = 'none';
        resultView.style.display = 'block';

        const condition = data.prediction;
        const confidence = data.confidence;
        const probabilities = data.probabilities || {};
        const explanation = data.explanation;
        const features = data.features || {};

        // Update Title & Badge
        document.getElementById('predictedCondition').textContent = condition;
        document.getElementById('confidenceBadge').textContent = `${confidence}% Confidence Score`;
        document.getElementById('confidencePercent').textContent = `${confidence}%`;

        // Update Progress Bar
        const bar = document.getElementById('confidenceBar');
        bar.style.width = '0%';
        setTimeout(() => {
            bar.style.width = `${confidence}%`;
        }, 50);

        // Update Icon & Colors
        const iconWrap = document.getElementById('conditionIconWrap');
        const badge = document.getElementById('conditionBadge');

        const config = {
            'Sunny': { icon: 'fa-sun', color: '#eab308', bg: '#fef08a', text: '#854d0e' },
            'Cloudy': { icon: 'fa-cloud', color: '#64748b', bg: '#e2e8f0', text: '#334155' },
            'Rainy': { icon: 'fa-cloud-showers-heavy', color: '#2563eb', bg: '#dbeafe', text: '#1e40af' },
            'Stormy': { icon: 'fa-bolt-lightning', color: '#4f46e5', bg: '#e0e7ff', text: '#3730a3' },
            'Foggy': { icon: 'fa-smog', color: '#0d9488', bg: '#ccfbf1', text: '#115e59' }
        }[condition] || { icon: 'fa-cloud-sun', color: '#1d4ed8', bg: '#e0f2fe', text: '#1d4ed8' };

        iconWrap.innerHTML = `<i class="fa-solid ${config.icon}" style="color: ${config.color};"></i>`;
        badge.style.background = config.bg;
        badge.style.color = config.text;

        // Scientific Explanation
        document.getElementById('predictionExplanation').textContent = explanation;

        // Summary Metric Tiles
        document.getElementById('summaryTemp').textContent = `${features.Temperature ?? '--'} °C`;
        document.getElementById('summaryHumidity').textContent = `${features.Humidity ?? '--'} %`;
        document.getElementById('summaryPressure').textContent = `${features.Atmospheric_Pressure ?? '--'} hPa`;
        document.getElementById('summaryWind').textContent = `${features.Wind_Speed ?? '--'} km/h`;

        // Probabilities Breakdown
        const probList = document.getElementById('probList');
        probList.innerHTML = '';

        const classOrder = ['Sunny', 'Cloudy', 'Rainy', 'Stormy', 'Foggy'];
        classOrder.forEach(cls => {
            const prob = probabilities[cls] !== undefined ? probabilities[cls] : 0;
            const pct = (prob * 100).toFixed(1);

            const row = document.createElement('div');
            row.className = 'prob-item';
            row.innerHTML = `
                <span style="width: 75px; text-align: left;">${cls}</span>
                <div class="bar-container">
                    <div class="bar-fill" style="width: ${pct}%;"></div>
                </div>
                <span style="width: 45px; text-align: right; color: var(--text-muted); font-size: 0.8rem;">${pct}%</span>
            `;
            probList.appendChild(row);
        });

        // Smooth scroll to result on mobile
        if (window.innerWidth < 1024) {
            document.getElementById('resultCard').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
    }
});
