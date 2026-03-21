import streamlit as st
import pandas as pd
import pickle
import numpy as np
from PIL import Image
import requests
from io import BytesIO

# Set page config
st.set_page_config(
    page_title="ASD Prediction System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main {
        background-color: #f0f4f8;
    }
    
    .header-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 30px;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 20px;
    }
    
    .section-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 15px;
        border-radius: 8px;
        margin: 20px 0 10px 0;
    }
    
    .success-box {
        background-color: #d4edda;
        border: 2px solid #28a745;
        padding: 15px;
        border-radius: 8px;
        color: #155724;
    }
    
    .warning-box {
        background-color: #fff3cd;
        border: 2px solid #ffc107;
        padding: 15px;
        border-radius: 8px;
        color: #856404;
    }
    
    .danger-box {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
        padding: 15px;
        border-radius: 8px;
        color: #721c24;
    }
    
    .info-box {
        background-color: #d1ecf1;
        border: 2px solid #17a2b8;
        padding: 15px;
        border-radius: 8px;
        color: #0c5460;
    }
    </style>
""", unsafe_allow_html=True)

# Load the model and encoders
@st.cache_resource
def load_model_and_encoders():
    with open('best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    return model, encoders

model, encoders = load_model_and_encoders()

# Header with title
st.markdown("""
    <div class="header-title">
        <h1>🧠 Autism Spectrum Disorder (ASD) Predictor</h1>
        <p><i>Advanced Machine Learning Based Screening System</i></p>
    </div>
""", unsafe_allow_html=True)

# Display banner image
try:
    st.image("https://images.unsplash.com/photo-1576091160550-112173f7f869?w=1200&h=300&fit=crop", 
             use_column_width=True, caption="Supporting Mental Health & Neurodiversity")
except:
    st.info("Image could not be loaded from the internet")

# Sidebar for information
with st.sidebar:
    st.markdown("## 📋 About This App")
    st.info("""
    This application uses a trained Random Forest machine learning model 
    to screen for potential Autism Spectrum Disorder (ASD) based on the 
    AQ-10 (Autism Spectrum Quotient) screening test.
    
    **Accuracy on Test Data: 81.88%**
    """)
    
    st.markdown("---")
    st.markdown("### ⚠️ Disclaimer")
    st.warning("""
    This tool is for educational and screening purposes only. 
    It should NOT be used as a substitute for professional medical diagnosis. 
    Please consult with a healthcare professional for accurate diagnosis.
    """)

# Main content area divided into sections
col1, col2 = st.columns([3, 1])

with col1:
    st.markdown('<div class="section-header"><h2>📝 Personal Information</h2></div>', unsafe_allow_html=True)
    
    col_a, col_b, col_c = st.columns(3)
    
    with col_a:
        age = st.number_input("👤 Age", min_value=0.0, max_value=100.0, value=25.0, step=0.1)
        gender_options = encoders['gender'].classes_
        gender = st.selectbox("🚹 Gender", gender_options)
    
    with col_b:
        ethnicity_options = encoders['ethnicity'].classes_
        ethnicity = st.selectbox("🌍 Ethnicity", ethnicity_options)
        jaundice_options = encoders['jaundice'].classes_
        jaundice = st.selectbox("🔍 Jaundice", jaundice_options)
    
    with col_c:
        country_options = encoders['contry_of_res'].classes_
        country = st.selectbox("🗺️ Country of Residence", country_options)
        austim_options = encoders['austim'].classes_
        austim = st.selectbox("👨‍👩‍👧 Family History of Autism", austim_options)

with col2:
    st.markdown('<div class="section-header"><h2>🖼️ Visual Info</h2></div>', unsafe_allow_html=True)
    try:
        st.image("https://images.unsplash.com/photo-1506126613408-eca07ce68773?w=300&h=300&fit=crop",
                caption="Healthcare", use_column_width=True)
    except:
        st.info("📷")

st.markdown('<div class="section-header"><h2>🧪 AQ-10 Test Information</h2></div>', unsafe_allow_html=True)

col_info1, col_info2 = st.columns(2)

with col_info1:
    used_app_options = encoders['used_app_before'].classes_
    used_app = st.selectbox("💻 Used Screening App Before", used_app_options)
    relation_options = encoders['relation'].classes_
    relation = st.selectbox("👥 Relation (Who is being screened)", relation_options)

with col_info2:
    result = st.number_input("📊 AQ-10 Screening Test Result Score", 
                            min_value=-10.0, max_value=20.0, value=5.0, step=0.1)

# AQ-10 Test Scores Section with tabs
st.markdown('<div class="section-header"><h2>✅ AQ-10 Test Questions (Answer 0=No, 1=Yes)</h2></div>', unsafe_allow_html=True)

# Create columns for AQ-10 scores with visual representation
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown("### 🎯 Questions 1-2")
    a1_score = st.radio("Q1: Prefer routines", [0, 1], key="a1")
    a2_score = st.radio("Q2: Interested in details", [0, 1], key="a2")

with col2:
    st.markdown("### 🎯 Questions 3-4")
    a3_score = st.radio("Q3: Repeat behaviors", [0, 1], key="a3")
    a4_score = st.radio("Q4: Conversation difficulties", [0, 1], key="a4")

with col3:
    st.markdown("### 🎯 Questions 5-6")
    a5_score = st.radio("Q5: Understand facial expressions", [0, 1], key="a5")
    a6_score = st.radio("Q6: Notice small details", [0, 1], key="a6")

with col4:
    st.markdown("### 🎯 Questions 7-8")
    a7_score = st.radio("Q7: Easily distracted", [0, 1], key="a7")
    a8_score = st.radio("Q8: Enjoy social activities", [0, 1], key="a8")

with col5:
    st.markdown("### 🎯 Questions 9-10")
    a9_score = st.radio("Q9: Good at social interactions", [0, 1], key="a9")
    a10_score = st.radio("Q10: Struggle with social cues", [0, 1], key="a10")

# Prediction section with buttons
st.markdown("---")
col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])

with col_btn1:
    predict_button = st.button("🔮 Make Prediction", use_container_width=True, 
                              help="Click to get ASD screening prediction")

with col_btn2:
    reset_button = st.button("🔄 Reset Form", use_container_width=True,
                            help="Clear all fields")

with col_btn3:
    info_button = st.button("ℹ️ View Feature Info", use_container_width=True,
                           help="Show feature requirements")

# Prediction logic
if predict_button:
    # Prepare input data
    input_data = {
        'A1_Score': a1_score,
        'A2_Score': a2_score,
        'A3_Score': a3_score,
        'A4_Score': a4_score,
        'A5_Score': a5_score,
        'A6_Score': a6_score,
        'A7_Score': a7_score,
        'A8_Score': a8_score,
        'A9_Score': a9_score,
        'A10_Score': a10_score,
        'age': age,
        'gender': gender,
        'ethnicity': ethnicity,
        'jaundice': jaundice,
        'austim': austim,
        'contry_of_res': country,
        'used_app_before': used_app,
        'result': result,
        'relation': relation
    }

    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])

    # Encode categorical columns
    for col in encoders:
        if col in input_df.columns:
            input_df[col] = encoders[col].transform(input_df[col])

    # Make prediction
    prediction = model.predict(input_df)[0]
    prediction_proba = model.predict_proba(input_df)[0]

    # Display result with styling
    st.markdown("---")
    st.markdown('<div class="section-header"><h2>🎯 Prediction Result</h2></div>', unsafe_allow_html=True)
    
    col_result1, col_result2 = st.columns(2)
    
    with col_result1:
        if prediction == 1:
            st.markdown("""
                <div class="danger-box">
                <h3>⚠️ Screening Positive for ASD</h3>
                <p>The model predicts a higher likelihood of ASD characteristics.</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
                <div class="success-box">
                <h3>✅ Screening Negative for ASD</h3>
                <p>The model predicts a lower likelihood of ASD characteristics.</p>
                </div>
            """, unsafe_allow_html=True)
    
    with col_result2:
        st.markdown("""
            <div class="info-box">
            <h4>📊 Confidence Score</h4>
            """, unsafe_allow_html=True)
        
        confidence = max(prediction_proba)
        st.metric("Confidence Level", f"{confidence:.2%}", 
                 delta=f"±{(1-confidence):.2%}")
        
        st.markdown("</div>", unsafe_allow_html=True)

    # Display detailed probabilities
    st.markdown('<h4>📈 Detailed Probabilities</h4>', unsafe_allow_html=True)
    
    prob_col1, prob_col2 = st.columns(2)
    
    with prob_col1:
        st.metric("🟢 No ASD Probability", f"{prediction_proba[0]:.4f}")
    
    with prob_col2:
        st.metric("🔴 ASD Probability", f"{prediction_proba[1]:.4f}")

    # Progress bar visualization
    st.markdown("**Probability Distribution:**")
    st.progress(prediction_proba[1], text=f"ASD Risk: {prediction_proba[1]:.2%}")

if reset_button:
    st.rerun()

if info_button:
    st.markdown('<div class="section-header"><h2>ℹ️ Feature Information</h2></div>', unsafe_allow_html=True)
    
    with st.expander("View Categorical Features", expanded=True):
        for feature in ['gender', 'ethnicity', 'jaundice', 'austim', 'contry_of_res', 'used_app_before', 'relation']:
            if feature in encoders:
                st.write(f"**{feature}**: {list(encoders[feature].classes_)}")
    
    with st.expander("View Numerical Features Ranges"):
        st.write("**Age**: 0-100 years")
        st.write("**AQ-10 Test Result**: -10 to 20")
        st.write("**AQ-10 Scores (A1-A10)**: 0 or 1")

# Footer with disclaimer
st.markdown("---")
st.markdown("""
    <div class="info-box" style="text-align: center;">
    <h4>⚕️ Important Medical Disclaimer</h4>
    <p>This application is designed for screening and educational purposes only. 
    The predictions should NOT be used for self-diagnosis or clinical decisions. 
    Please consult with qualified healthcare professionals and specialists for proper ASD assessment and diagnosis.</p>
    </div>
""", unsafe_allow_html=True)

# Add footer
st.markdown("---")
col_footer1, col_footer2, col_footer3 = st.columns(3)

with col_footer1:
    st.markdown("### 🏥 Medical Advisory")
    st.caption("Consult professionals for diagnosis")

with col_footer2:
    st.markdown("### 📊 Model Performance")
    st.caption("Test Accuracy: 81.88%")

with col_footer3:
    st.markdown("### 🔒 Privacy")
    st.caption("All data processed locally")