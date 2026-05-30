// Global helpers used across pages

document.addEventListener('DOMContentLoaded', () => {
  // Highlight active nav link based on current path
  const path = window.location.pathname;
  document.querySelectorAll('.nav-item').forEach(el => {
    if (el.getAttribute('href') === path) {
      el.classList.add('active');
    }
  });
});
