# Add remote repository
git remote add origin https://github.com/yourusername/autism-prediction.git

# Push to remote
git push -u origin main# 🧠 Autism Spectrum Disorder (ASD) Prediction System

A machine learning-based web application that predicts the likelihood of Autism Spectrum Disorder (ASD) using the AQ-10 screening test combined with demographic and clinical information.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Information](#model-information)
- [API Documentation](#api-documentation)
- [Disclaimer](#disclaimer)

## 🎯 Overview

This project implements a complete machine learning pipeline for ASD prediction including:
- **Data Processing**: Exploratory Data Analysis (EDA), data cleaning, and preprocessing
- **Model Training**: Hyperparameter tuning with Decision Tree, Random Forest, and XGBoost
- **Web Interface**: An interactive Streamlit web application with colorful UI
- **Predictive API**: Reusable Python class for programmatic predictions

**Model Performance:**
- Cross-validation Accuracy: 93%
- Test Set Accuracy: 81.88%
- Algorithm: Random Forest Classifier
- Features: 19 input features including AQ-10 scores, demographics, and medical history

## ✨ Features

### 1. **Jupyter Notebook (`Autism_Preidiction_using_machine_Learning.ipynb`)**
   - Complete data exploration and visualization
   - Data preprocessing and feature engineering
   - Model training and evaluation
   - Cross-validation and hyperparameter tuning

### 2. **Web Application (`app.py`)**
   - 🎨 Beautiful, colorful Streamlit interface
   - 🖼️ Integrated banner images
   - 📊 Real-time prediction with confidence scores
   - 📈 Visual probability distributions
   - 🎯 Interactive AQ-10 questionnaire
   - 📋 Sidebar with medical disclaimer

### 3. **Predictive System (`predictive_system.py`)**
   - Object-oriented prediction engine
   - Input validation
   - Automatic encoding of categorical features
   - Reusable API for other applications

### 4. **Testing (`test_prediction.py`)**
   - Comprehensive test cases
   - Example predictions (positive and negative)
   - Validation of model and encoders

## 📁 Project Structure

```
Autism_Prediction/
├── Autism_Preidiction_using_machine_Learning.ipynb  # Main analysis notebook
├── app.py                                            # Streamlit web application
├── predictive_system.py                              # Prediction engine class
├── test_prediction.py                                # Test script
├── train.csv                                         # Training dataset
├── best_model.pkl                                    # Trained Random Forest model
├── encoders.pkl                                      # Label encoders for features
├── requirements.txt                                  # Python dependencies
├── .gitignore                                        # Git ignore rules
├── README.md                                         # This file
└── .venv/                                            # Virtual environment
```

## 🚀 Installation

### Prerequisites
- Python 3.7+
- pip or conda

### Step 1: Clone the Repository
```bash
git clone <repository-url>
cd Autism_Prediction
```

### Step 2: Create Virtual Environment
```bash
python -m venv .venv
.\.venv\Scripts\activate  # On Windows
source .venv/bin/activate # On Mac/Linux
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Install Required Packages
```bash
pip install streamlit pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn pillow
```

## 💻 Usage

### Option 1: Run Streamlit Web Application
```bash
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

### Option 2: Use Predictive System Programmatically

```python
from predictive_system import AutismPredictionSystem

# Initialize the system
predictor = AutismPredictionSystem()

# Prepare input data
input_data = {
    'A1_Score': 1, 'A2_Score': 1, 'A3_Score': 1,
    'A4_Score': 0, 'A5_Score': 1, 'A6_Score': 0,
    'A7_Score': 1, 'A8_Score': 1, 'A9_Score': 1,
    'A10_Score': 1,
    'age': 7.0,
    'gender': 'm',  # 'f' or 'm'
    'ethnicity': 'Asian',
    'jaundice': 'yes',  # 'yes' or 'no'
    'austim': 'yes',    # 'yes' or 'no'
    'contry_of_res': 'United States',
    'used_app_before': 'no',
    'result': 14.851484,
    'relation': 'Others'  # 'Others' or 'Self'
}

# Make prediction
result = predictor.predict(input_data)

if result['success']:
    print(f"Prediction: {result['prediction_label']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Probability (ASD): {result['probability_asd']:.4f}")
```

### Option 3: Run Tests
```bash
python test_prediction.py
```

## 📊 Model Information

### Training Data
- **Dataset Size**: 800 samples
- **Target Variable**: Class/ASD (0: No ASD, 1: ASD)
- **Class Distribution**: 639 negative, 161 positive (imbalanced)
- **Handling Imbalance**: SMOTE (Synthetic Minority Oversampling)

### Features (19 total)
| Category | Features |
|----------|----------|
| **AQ-10 Test Scores** | A1_Score to A10_Score (binary: 0 or 1) |
| **Demographics** | age, gender, ethnicity, country_of_residence |
| **Medical History** | jaundice, family_history_of_autism |
| **Behavioral** | used_app_before, relation |
| **Test Results** | result (AQ-10 screening score) |

### Best Model
- **Algorithm**: Random Forest Classifier
- **Hyperparameters**:
  - n_estimators: 50
  - max_depth: 20
  - bootstrap: False
- **Cross-Validation Accuracy**: 93%
- **Test Accuracy**: 81.88%

### Performance Metrics (Test Set)
```
Precision (ASD): 0.59
Recall (ASD): 0.64
F1-Score (ASD): 0.61
Accuracy: 0.82
```

## 📡 API Documentation

### AutismPredictionSystem Class

#### `__init__(model_path='best_model.pkl', encoders_path='encoders.pkl')`
Initialize the prediction system with model and encoders.

#### `predict(input_dict: dict) -> dict`
Make a prediction based on input features.

**Returns**: Dictionary with keys:
- `success`: Boolean indicating if prediction was successful
- `prediction`: 0 (No ASD) or 1 (ASD)
- `prediction_label`: Human-readable prediction
- `probability_no_asd`: Probability of no ASD
- `probability_asd`: Probability of ASD
- `confidence`: Maximum probability
- `error`: Error message if unsuccessful

#### `validate_input(input_dict: dict) -> tuple`
Validate input data. Returns (is_valid, message).

#### `get_feature_requirements() -> dict`
Get information about required features and valid values.

## 🏥 Disclaimer

**IMPORTANT:** This application is designed for **screening and educational purposes only**. 

⚠️ **The predictions should NOT be used for:**
- Self-diagnosis
- Clinical decision making
- As a substitute for professional medical advice

🔗 **Please consult with qualified healthcare professionals and specialists for:**
- Proper ASD assessment
- Clinical diagnosis
- Treatment recommendations
- Mental health support

This tool is an aid for screening based on machine learning patterns in historical data. Professional evaluation is essential.

## 👨‍💻 Development

### Technologies Used
- **Python 3.13**
- **Streamlit** - Web interface
- **Scikit-learn** - Machine learning
- **XGBoost** - Gradient boosting
- **Pandas & NumPy** - Data processing
- **Matplotlib & Seaborn** - Visualization
- **Pickle** - Model serialization

### Project Files Description

| File | Purpose |
|------|---------|
| `Autism_Preidiction_using_machine_Learning.ipynb` | Data exploration, analysis, and model training |
| `app.py` | Streamlit web application interface |
| `predictive_system.py` | Reusable prediction engine |
| `test_prediction.py` | Testing and validation script |
| `best_model.pkl` | Trained Random Forest model |
| `encoders.pkl` | Categorical feature encoders |

## 📦 Dependencies

See `requirements.txt` for complete list. Main packages:
```
streamlit==1.28.0
pandas==2.0.0
numpy==1.24.0
scikit-learn==1.3.0
xgboost==2.0.0
imbalanced-learn==0.11.0
matplotlib==3.7.0
seaborn==0.12.0
Pillow==10.0.0
```

## 🔗 How to Run (Quick Start)

1. **Clone & Setup**:
   ```bash
   git clone <repo-url>
   cd Autism_Prediction
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Run Web App**:
   ```bash
   streamlit run app.py
   ```

3. **Access**: Open `http://localhost:8501` in browser

## 📝 Notes

- The model was trained on 800 samples with imbalanced classes
- SMOTE was applied to handle class imbalance
- Outliers were handled using IQR method
- Label encoding was applied to categorical features
- All predictions should be validated by medical professionals

## 📧 Contact & Support

For issues, suggestions, or questions, please open an issue in the repository.

## 📄 License

This project is provided for educational purposes. Use responsibly and consult healthcare professionals for any medical-related decisions.

---

**Last Updated**: March 21, 2026  
**Version**: 1.0.0
