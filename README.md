# ML Lab

Interactive, step-by-step machine learning course: **29 lessons in 9 modules**, from beginner to intermediate. Plain HTML/CSS/JS, no build step.

**Live site:** https://ml-lab-lake.vercel.app

## What's inside
- **Modules:** Foundations, Regression & Optimisation, Classification, Ensembles, Unsupervised Learning, Semi-Supervised Learning, Neural Networks, Evaluating Models, Reinforcement Learning.
- **Step-by-step animations:** every algorithm is implemented from scratch in JavaScript and can be stepped through iteration by iteration, with pseudocode highlighting and an iteration log.
- **Code snippets:** each lesson has runnable Python (scikit-learn, from-scratch NumPy, and PyTorch for some), with a copy button. All 43 snippets were executed to verify they run.
- **Lesson tests:** every lesson ends with a short test (pass mark 60%).
- **Certificate:** passing all 29 tests unlocks a personalised certificate, downloadable as PNG or printable as PDF.
- **Cheatsheets**, search, light/dark theme and progress tracking.

## Demo video
[demo/suhaib_mscs26009.mp4](demo/suhaib_mscs26009.mp4): a 2.5-minute narrated walkthrough (subtitles in `demo/suhaib_mscs26009.srt`).

## Run locally
Open `index.html`, or run `python -m http.server` in this folder and visit http://localhost:8000.

## Deploy
It is a static site, so `vercel --prod` (or dropping the folder on Netlify) is enough.

## Controls
`←` / `→` change step, `R` replays the step. Progress is stored in the browser (localStorage), so it is per device and per browser.

## Structure
`engine.js` (shell, router, stage API, ML helpers) · `lessons/*.js` (one file per module) · `lessons/tests.js` (lesson tests) · `lessons/code.js` (code snippets) · `style.css`.

Developed by Suhaib Ahmad.
