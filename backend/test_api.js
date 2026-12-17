const http = require('http');
const { app, server } = require('./server');

const postData = JSON.stringify({
    Temperature: 28.5,
    Humidity: 40.0,
    Atmospheric_Pressure: 1018.0,
    Wind_Speed: 8.0,
    Cloud_Cover: 12.0,
    Precipitation: 0.0,
    Wind_Direction: "North",
    Visibility: 19.0
});

const req = http.request({
    hostname: 'localhost',
    port: 5000,
    path: '/api/predict',
    method: 'POST',
    headers: {
        'Content-Type': 'application/json',
        'Content-Length': Buffer.byteLength(postData)
    }
}, (res) => {
    let body = '';
    res.on('data', chunk => body += chunk);
    res.on('end', () => {
        console.log('HTTP Status:', res.statusCode);
        console.log('API Response:', body);
        server.close();
        process.exit(0);
    });
});

req.on('error', (err) => {
    console.error('Request error:', err);
    server.close();
    process.exit(1);
});

req.write(postData);
req.end();
