# Predictive Assurance

## AI-Powered Risk-Based UAT Planning for Audit Documentation Systems

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/)

Predictive Assurance is an intelligent system that helps audit testing teams focus their efforts on historically fragile areas by analyzing past defect patterns and predicting risk levels for User Acceptance Testing (UAT) planning.

## 🎯 Key Features

- **Dual Query Modes**: Search by Audit Standard only OR Standard + Module combination
- **ML-Powered Predictions**: Random Forest classifier with 98% accuracy
- **Smart Explanations**: Audit-specific reasoning and testing scenarios
- **Visual Analytics**: Interactive dashboards and risk heatmaps
- **Real-Time Processing**: Instant predictions with no lag
- **Privacy-First Design**: Rule-based fallback, no external dependency required
- **KPMG Branded Interface**: Professional design with KPMG color scheme

## 📋 System Overview

This system analyzes historical defect data across audit modules to predict High/Medium/Low risk levels. It provides:

- Risk predictions for UAT planning
- Audit-specific testing guidance
- Resource allocation recommendations
- Visual risk heatmaps and analytics

**Important Notes:**
- Does NOT generate test cases (use CMD for that)
- Does NOT make Pass/Fail decisions
- Does NOT replace tester judgment

## 🚀 Installation

### Prerequisites

- Python 3.8+
- Streamlit
- Required Python packages (see requirements below)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd predictive_assurance
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install streamlit pandas numpy scikit-learn joblib plotly requests google-generativeai
```

4. Set up GenAI API keys (optional):
```bash
export GEMINI_API_KEY="your-gemini-api-key"
# For Ollama, ensure it's running locally
```

5. Run the application:
```bash
streamlit run app.py
```

## 📊 Usage

1. **Home Page**: View system overview and statistics
2. **Risk Analysis Page**: Input audit standard and optionally module to get risk predictions
3. **Visual Analytics**: Explore risk heatmaps and historical patterns

### Input Parameters

- **Audit Standard**: Required (e.g., SOX, IFRS, GAAP)
- **Module Name**: Optional (e.g., Revenue, Inventory, Fixed Assets)

### Output

- Risk Level: High/Medium/Low
- Confidence Score
- AI-Generated Explanations
- Testing Recommendations

## 🏗️ Project Structure

```
predictive_assurance/
├── app.py                 # Main Streamlit application
├── app_clean.py          # Clean version of the app
├── config.py             # Configuration and audit knowledge base
├── README.md             # This file
├── data/
│   ├── historical_data.csv       # Historical defect data
│   ├── historical_data_500.csv   # Expanded dataset
│   └── generate_synthetic_data.py # Data generation script
├── genai/
│   ├── unified_client.py         # Unified GenAI client
│   ├── gemini_client.py          # Google Gemini integration
│   └── ollama_client.py          # Ollama local LLM integration
├── ml/
│   ├── predict_risk.py           # Risk prediction logic
│   └── train_model.py            # Model training script
└── utils/
    └── preprocessing.py          # Data preprocessing utilities
```

## ⚙️ Configuration

### GenAI Backends

The system supports multiple AI backends:

- **Google Gemini**: Cloud-based, requires API key
- **Ollama**: Local LLM (DeepSeek-R1 8B), no API key needed
- **Rule-based Fallback**: No AI dependency

### Model Configuration

- **Algorithm**: Random Forest Classifier
- **Accuracy**: 98% on test data
- **Features**: Audit standard, module characteristics, historical patterns

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

© 2025 akshay All rights reserved.

## 📞 Support

For support or questions, please contact the development team.

## 🔍 Technical Details

- **Framework**: Streamlit
- **ML Library**: scikit-learn
- **Visualization**: Plotly
- **AI Integration**: Google Generative AI, Ollama
- **Data Processing**: pandas, numpy
- **Deployment**: Ready for Streamlit Cloud or local deployment
