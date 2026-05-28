# Real Estate Price Analyzer 🏠

Analyzes Indian property prices across 8 cities
and predicts property values using ML.

## Live Demo
[Click here](https://real-estate-analyzer-uenfuag2dmthyskdxy8rew.streamlit.app)

## Features
- 800 property listings across 8 Indian cities
- City deep dive with locality-level analysis
- Price by BHK, furnishing, age, floor
- Area vs price scatter plots
- ML price predictor with EMI calculator
- Price/sqft heatmap: city × property type
- Download listings as CSV

## Cities Covered
Mumbai, Delhi, Bangalore, Hyderabad,
Pune, Chennai, Kolkata, Bhubaneswar

## Model
Gradient Boosting Regressor
R² ~0.92 | Features: 12

## Tools Used
- Python, Streamlit, Plotly, Scikit-learn, Pandas

## How to Run Locally
pip install streamlit pandas numpy plotly scikit-learn
streamlit run app.py
