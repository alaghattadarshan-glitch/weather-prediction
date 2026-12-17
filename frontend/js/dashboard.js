/**
 * WeatherPredict AI - Dashboard Analytics & Chart.js Visualizations
 * College Machine Learning Mini Project
 */

let conditionChartInstance = null;
let comparisonChartInstance = null;
let scatterChartInstance = null;

document.addEventListener('DOMContentLoaded', () => {
    loadDashboardData();

    const refreshBtn = document.getElementById('refreshTableBtn');
    if (refreshBtn) {
        refreshBtn.addEventListener('click', () => {
            loadDashboardData();
        });
    }

    // Auto-refresh stats every 15 seconds
    setInterval(loadDashboardData, 15000);
});

async function loadDashboardData() {
    try {
        // Fetch real stats and model evaluation metrics from backend API
        const [statsRes, modelRes] = await Promise.all([
            fetch('/api/stats'),
            fetch('/api/model-info')
        ]);

        const statsData = statsRes.ok ? await statsRes.json() : null;
        const modelData = modelRes.ok ? await modelRes.json() : null;

        updateSummaryCards(statsData, modelData);
        renderConditionChart(statsData);
        renderModelComparisonChart(modelData);
        renderRecentActivity(statsData);
        renderScatterTrend(statsData);
    } catch (err) {
        console.error('Error fetching dashboard telemetry:', err);
    }
}

function updateSummaryCards(stats, modelInfo) {
    if (stats) {
        const total = stats.totalPredictions ?? 0;
        document.getElementById('statTotalPredictions').textContent = total.toLocaleString();

        const mostFreq = stats.mostFrequentCondition || 'N/A';
        document.getElementById('statMostFrequent').textContent = mostFreq;
    }

    if (modelInfo && modelInfo.data) {
        const bestModel = modelInfo.data.best_model || 'Random Forest';
        const bestAcc = modelInfo.data.models[bestModel]?.accuracy ?? 99.86;

        document.getElementById('statAccuracy').textContent = `${bestAcc}%`;
        document.getElementById('statModelName').textContent = bestModel;
    }
}

function renderConditionChart(stats) {
    const ctx = document.getElementById('conditionChart');
    if (!ctx) return;

    const conditionCounts = stats?.conditionCounts || {
        'Sunny': 4,
        'Cloudy': 3,
        'Rainy': 5,
        'Stormy': 2,
        'Foggy': 1
    };

    // If all zeros, show balanced placeholder for demo
    const totalCount = Object.values(conditionCounts).reduce((a, b) => a + b, 0);
    const labels = Object.keys(conditionCounts);
    const dataValues = totalCount === 0 ? [5, 4, 3, 2, 2] : Object.values(conditionCounts);

    const colors = {
        'Sunny': '#eab308',
        'Cloudy': '#64748b',
        'Rainy': '#2563eb',
        'Stormy': '#4f46e5',
        'Foggy': '#0d9488'
    };

    if (conditionChartInstance) {
        conditionChartInstance.destroy();
    }

    conditionChartInstance = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: dataValues,
                backgroundColor: labels.map(l => colors[l] || '#1d4ed8'),
                borderWidth: 2,
                borderColor: '#ffffff',
                hoverOffset: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'right',
                    labels: {
                        font: { family: 'Segoe UI', size: 12, weight: 600 },
                        padding: 14
                    }
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const val = context.raw;
                            const total = context.dataset.data.reduce((a, b) => a + b, 0);
                            const pct = ((val / total) * 100).toFixed(1);
                            return ` ${context.label}: ${val} (${pct}%)`;
                        }
                    }
                }
            },
            cutout: '65%'
        }
    });
}

function renderModelComparisonChart(modelInfo) {
    const ctx = document.getElementById('modelComparisonChart');
    if (!ctx) return;

    let models = ['Decision Tree', 'Random Forest', 'Logistic Regression', 'K-Nearest Neighbors'];
    let accuracyData = [99.14, 99.86, 99.86, 99.57];
    let f1Data = [99.14, 99.86, 99.86, 99.57];

    if (modelInfo && modelInfo.data && modelInfo.data.models) {
        const mObj = modelInfo.data.models;
        models = Object.keys(mObj);
        accuracyData = models.map(m => mObj[m].accuracy);
        f1Data = models.map(m => mObj[m].f1_score);
    }

    if (comparisonChartInstance) {
        comparisonChartInstance.destroy();
    }

    comparisonChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: models,
            datasets: [
                {
                    label: 'Accuracy (%)',
                    data: accuracyData,
                    backgroundColor: '#1d4ed8',
                    borderRadius: 6
                },
                {
                    label: 'F1-Score (%)',
                    data: f1Data,
                    backgroundColor: '#38bdf8',
                    borderRadius: 6
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    min: 95,
                    max: 100,
                    ticks: {
                        callback: val => `${val}%`,
                        font: { size: 11 }
                    },
                    grid: { color: '#f1f5f9' }
                },
                x: {
                    ticks: {
                        font: { weight: 600, size: 11 }
                    },
                    grid: { display: false }
                }
            },
            plugins: {
                legend: {
                    position: 'top',
                    labels: { font: { weight: 600 } }
                }
            }
        }
    });
}

function renderScatterTrend(stats) {
    const ctx = document.getElementById('scatterTrendChart');
    if (!ctx) return;

    const history = stats?.recentPredictions || [];
    let scatterData = [];

    if (history.length > 0) {
        scatterData = history.map(item => ({
            x: item.inputs?.Temperature ?? 20,
            y: item.inputs?.Humidity ?? 50,
            condition: item.prediction
        }));
    } else {
        // Fallback default points for initial display
        scatterData = [
            { x: 31, y: 35, condition: 'Sunny' },
            { x: 28, y: 45, condition: 'Sunny' },
            { x: 20, y: 70, condition: 'Cloudy' },
            { x: 18, y: 88, condition: 'Rainy' },
            { x: 16, y: 92, condition: 'Rainy' },
            { x: 22, y: 95, condition: 'Stormy' },
            { x: 8, y: 98, condition: 'Foggy' }
        ];
    }

    const pointColors = scatterData.map(d => {
        const map = {
            'Sunny': '#eab308',
            'Cloudy': '#64748b',
            'Rainy': '#2563eb',
            'Stormy': '#4f46e5',
            'Foggy': '#0d9488'
        };
        return map[d.condition] || '#1d4ed8';
    });

    if (scatterChartInstance) {
        scatterChartInstance.destroy();
    }

    scatterChartInstance = new Chart(ctx, {
        type: 'scatter',
        data: {
            datasets: [{
                label: 'Prediction Inputs (Temp vs Humidity)',
                data: scatterData,
                backgroundColor: pointColors,
                pointRadius: 8,
                pointHoverRadius: 11
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    title: {
                        display: true,
                        text: 'Temperature (°C)',
                        font: { weight: 700 }
                    },
                    grid: { color: '#f1f5f9' }
                },
                y: {
                    title: {
                        display: true,
                        text: 'Relative Humidity (%)',
                        font: { weight: 700 }
                    },
                    grid: { color: '#f1f5f9' },
                    min: 0,
                    max: 100
                }
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: function(ctx) {
                            const raw = ctx.raw;
                            return ` Condition: ${raw.condition} | Temp: ${raw.x}°C | Humidity: ${raw.y}%`;
                        }
                    }
                }
            }
        }
    });
}

function renderRecentActivity(stats) {
    const tbody = document.getElementById('historyTableBody');
    if (!tbody) return;

    const history = stats?.recentPredictions || [];

    if (history.length === 0) {
        tbody.innerHTML = `
            <tr>
                <td colspan="8" style="text-align: center; color: var(--text-muted); padding: 2rem;">
                    No recent predictions logged yet. Try running predictions from the <a href="prediction.html" style="color: var(--primary-blue); font-weight: 700;">Prediction Page</a>!
                </td>
            </tr>
        `;
        return;
    }

    tbody.innerHTML = '';
    history.forEach(item => {
        const timeStr = new Date(item.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        const inputs = item.inputs || {};
        const cond = item.prediction;

        const row = document.createElement('tr');
        row.innerHTML = `
            <td style="font-weight: 600; color: var(--primary-navy);">${timeStr}</td>
            <td>${inputs.Temperature ?? '--'}°C</td>
            <td>${inputs.Humidity ?? '--'}%</td>
            <td>${inputs.Atmospheric_Pressure ?? '--'}</td>
            <td>${inputs.Wind_Speed ?? '--'}</td>
            <td>${inputs.Wind_Direction ?? '--'}</td>
            <td>
                <span class="badge-condition ${cond}">
                    <i class="fa-solid fa-circle" style="font-size: 0.5rem;"></i> ${cond}
                </span>
            </td>
            <td style="font-weight: 700; color: var(--primary-blue);">${item.confidence}%</td>
        `;
        tbody.appendChild(row);
    });
}
