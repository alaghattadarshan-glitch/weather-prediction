/**
 * Weather Prediction System - Main Express.js Server
 * College Machine Learning Mini Project
 * --------------------------------------------------
 * Communicates with Python ML pipeline via child_process
 * Serves modern dashboard frontend and visualization assets
 */

const express = require('express');
const cors = require('cors');
const path = require('path');
const predictionRoutes = require('./routes/prediction');

const app = express();
const PORT = process.env.PORT || 5000;

// Middleware
app.use(cors());
app.use(express.json());
app.use(express.urlencoded({ extended: true }));

// Request logging
app.use((req, res, next) => {
    const timestamp = new Date().toLocaleTimeString();
    console.log(`[${timestamp}] ${req.method} ${req.url}`);
    next();
});

// Health check endpoint
app.get('/api/health', (req, res) => {
    res.json({
        status: 'UP',
        timestamp: new Date().toISOString(),
        service: 'Weather Prediction System API',
        runtime: {
            node: process.version,
            platform: process.platform
        }
    });
});

// API Routes
app.use('/api', predictionRoutes);

// Static assets: Machine Learning Visualizations
app.use('/visualizations', express.static(path.join(__dirname, '..', 'ml', 'visualizations')));

// Static assets: Frontend UI (HTML, CSS, JS, Images)
app.use(express.static(path.join(__dirname, '..', 'frontend')));

// Friendly page routing aliases
app.get(['/predict', '/prediction'], (req, res) => {
    res.sendFile(path.join(__dirname, '..', 'frontend', 'prediction.html'));
});

app.get('/dashboard', (req, res) => {
    res.sendFile(path.join(__dirname, '..', 'frontend', 'dashboard.html'));
});

app.get('/about', (req, res) => {
    res.sendFile(path.join(__dirname, '..', 'frontend', 'about.html'));
});

// Fallback to index.html for single page navigation
app.get('*', (req, res) => {
    res.sendFile(path.join(__dirname, '..', 'frontend', 'index.html'));
});

// Global error handler
app.use((err, req, res, next) => {
    console.error('Unhandled server error:', err);
    res.status(500).json({
        success: false,
        message: 'Internal server error occurred.',
        error: process.env.NODE_ENV === 'development' ? err.message : undefined
    });
});

// Start listening when run directly (not in Vercel serverless)
if (!process.env.VERCEL && require.main === module) {
    app.listen(PORT, () => {
        console.log(`=======================================================`);
        console.log(`   🌤️  WeatherPredict AI - Web Server Started `);
        console.log(`   📡  Port: http://localhost:${PORT}`);
        console.log(`   🌐  Environment: ${process.env.NODE_ENV || 'development'}`);
        console.log(`=======================================================`);
    });
}

module.exports = app;
