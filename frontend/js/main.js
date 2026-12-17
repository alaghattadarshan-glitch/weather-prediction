/**
 * WeatherPredict AI - Main JavaScript
 * Handles navigation, mobile drawer, and server status checks
 */

document.addEventListener('DOMContentLoaded', () => {
    // Mobile navigation toggle
    const mobileToggle = document.querySelector('.mobile-toggle');
    const navLinks = document.querySelector('.nav-links');

    if (mobileToggle && navLinks) {
        mobileToggle.addEventListener('click', () => {
            navLinks.classList.toggle('open');
            mobileToggle.innerHTML = navLinks.classList.contains('open') ? '✕' : '☰';
        });
    }

    // Highlight current page
    const currentPath = window.location.pathname.split('/').pop() || 'index.html';
    const links = document.querySelectorAll('.nav-link');
    links.forEach(link => {
        const href = link.getAttribute('href');
        if (href === currentPath || (currentPath === '' && href === 'index.html')) {
            link.classList.add('active');
        }
    });

    // Optional server health check
    checkServerHealth();
});

async function checkServerHealth() {
    try {
        const res = await fetch('/api/health');
        if (res.ok) {
            const data = await res.json();
            console.log('[System] Connected to WeatherPredict AI Backend:', data);
        }
    } catch (e) {
        console.warn('[System] Backend server is not currently reachable:', e);
    }
}
