"""
Streamlit App - Breast Cancer Detection ML Project
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from eda import load_data, get_basic_info, plot_target_distribution, plot_correlation_matrix, get_statistics
from train_models import preprocess_data, train_and_evaluate_models, get_best_model, save_model, load_saved_model
import os
import time

# Page configuration
st.set_page_config(
    page_title="🎗️ Breast Cancer Detection",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        background-color: #4ECDC4;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 0.5rem 2rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #45b8b0;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .metric-card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: white;
        border-radius: 10px 10px 0 0;
        padding: 10px 20px;
    }
    h1 {
        color: #2C3E50;
        font-weight: 700;
    }
    h2, h3 {
        color: #34495E;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'model_results' not in st.session_state:
    st.session_state.model_results = None

# Title and description
st.title("🎗️ Breast Cancer Detection ML Project")
st.markdown("### *A Machine Learning Classification System*")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/medical-doctor.png", width=80)
    st.title("📊 Navigation")
    st.markdown("---")
    
    page = st.radio(
        "Choose a section:",
        ["🏠 Home", "📈 EDA", "🤖 Train Models", "🔮 Prediction"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown("### 📋 About Dataset")
    st.info("""
    **Breast Cancer Wisconsin Dataset**
    - 569 samples
    - 30 features
    - 2 classes (Benign/Malignant)
    - Fast training time
    """)

# Home Page
if page == "🏠 Home":
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("## 🎯 Project Overview")
        st.markdown("""
        This project demonstrates a complete **Machine Learning pipeline** for breast cancer detection:
        
        ✅ **Exploratory Data Analysis (EDA)**  
        ✅ **Model Development & Hyperparameter Tuning**  
        ✅ **Performance Comparison of 7 Algorithms**  
        ✅ **Interactive Prediction Interface**
        
        ---
        
        ### 🤖 Models Used:
        1. Logistic Regression
        2. Decision Tree
        3. Random Forest
        4. Support Vector Machine (SVM)
        5. K-Nearest Neighbors (KNN)
        6. Gradient Boosting
        7. AdaBoost
        """)
    
    with col2:
        st.markdown("## 🚀 Quick Start")
        st.markdown("""
        **Steps:**
        
        1️⃣ Explore data in **EDA** section  
        2️⃣ Train models in **Train Models**  
        3️⃣ Make predictions in **Prediction**
        
        ---
        
        **Technologies:**
        - 🐍 Python
        - 🎨 Streamlit
        - 🔬 Scikit-learn
        - 📊 Pandas & Seaborn
        """)
    
    # Load data button
    st.markdown("---")
    if st.button("🔄 Load Dataset", use_container_width=True):
        with st.spinner("Loading data..."):
            time.sleep(1)
            df, feature_names, target_names = load_data()
            st.session_state.df = df
            st.session_state.feature_names = feature_names
            st.session_state.target_names = target_names
            st.session_state.data_loaded = True
            st.success("✅ Dataset loaded successfully!")
            st.balloons()

# EDA Page
elif page == "📈 EDA":
    st.markdown("## 📊 Exploratory Data Analysis")
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load the dataset from the Home page first!")
    else:
        df = st.session_state.df
        
        # Tabs for different analyses
        tab1, tab2, tab3, tab4 = st.tabs(["📋 Overview", "📊 Statistics", "📈 Visualizations", "🔗 Correlations"])
        
        with tab1:
            st.markdown("### Dataset Overview")
            info = get_basic_info(df)
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("📝 Samples", info['shape'][0])
            col2.metric("🔢 Features", info['shape'][1] - 1)
            col3.metric("❌ Missing Values", info['missing_values'])
            col4.metric("🔄 Duplicates", info['duplicates'])
            
            st.markdown("### Target Distribution")
            col1, col2 = st.columns([1, 1])
            with col1:
                st.write("**Class Counts:**")
                st.write(f"- Benign (1): {info['target_distribution'][1]}")
                st.write(f"- Malignant (0): {info['target_distribution'][0]}")
            with col2:
                st.write("**Class Ratio:**")
                total = sum(info['target_distribution'].values())
                st.write(f"- Benign: {info['target_distribution'][1]/total*100:.1f}%")
                st.write(f"- Malignant: {info['target_distribution'][0]/total*100:.1f}%")
            
            st.markdown("### Sample Data")
            st.dataframe(df.head(10), use_container_width=True)
        
        with tab2:
            st.markdown("### Statistical Summary")
            stats = get_statistics(df)
            st.dataframe(stats, use_container_width=True)
        
        with tab3:
            st.markdown("### Target Distribution")
            fig = plot_target_distribution(df)
            st.pyplot(fig)
        
        with tab4:
            st.markdown("### Correlation Matrix")
            st.info("Showing correlations for top 10 features for clarity")
            fig = plot_correlation_matrix(df)
            st.pyplot(fig)

# Train Models Page
elif page == "🤖 Train Models":
    st.markdown("## 🎯 Model Training & Comparison")
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load the dataset from the Home page first!")
    else:
        df = st.session_state.df
        
        st.markdown("### Training Configuration")
        col1, col2 = st.columns(2)
        with col1:
            test_size = st.slider("Test Size (%)", 10, 40, 20) / 100
        with col2:
            random_state = st.number_input("Random State", 1, 100, 42)
        
        if st.button("🚀 Train All Models", use_container_width=True):
            with st.spinner("🔄 Training 7 models with hyperparameter tuning..."):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Preprocess data
                status_text.text("Preprocessing data...")
                progress_bar.progress(10)
                X_train, X_test, y_train, y_test, scaler = preprocess_data(df, test_size, random_state)
                
                # Train models
                status_text.text("Training models...")
                progress_bar.progress(30)
                results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
                progress_bar.progress(80)
                
                # Get best model
                status_text.text("Selecting best model...")
                best_model_name, best_model_info = get_best_model(results)
                progress_bar.progress(90)
                
                # Save model
                status_text.text("Saving best model...")
                save_model(
                    best_model_info['model'],
                    scaler,
                    best_model_name,
                    best_model_info,
                    best_model_info['best_params']
                )
                progress_bar.progress(100)
                status_text.text("✅ Training completed!")
                
                st.session_state.model_results = results
                st.session_state.best_model_name = best_model_name
                st.session_state.models_trained = True
                
                time.sleep(0.5)
                st.success(f"🎉 Best Model: **{best_model_name}** with {best_model_info['accuracy']:.4f} accuracy!")
                st.balloons()
        
        # Display results
        if st.session_state.models_trained and st.session_state.model_results:
            st.markdown("---")
            st.markdown("### 📊 Model Performance Comparison")
            
            results = st.session_state.model_results
            
            # Create comparison dataframe
            comparison_df = pd.DataFrame({
                'Model': list(results.keys()),
                'Accuracy': [results[m]['accuracy'] for m in results.keys()],
                'Precision': [results[m]['precision'] for m in results.keys()],
                'Recall': [results[m]['recall'] for m in results.keys()],
                'F1-Score': [results[m]['f1_score'] for m in results.keys()]
            }).sort_values('Accuracy', ascending=False)
            
            # Display table
            st.dataframe(
                comparison_df.style.highlight_max(axis=0, subset=['Accuracy', 'Precision', 'Recall', 'F1-Score']),
                use_container_width=True
            )
            
            # Visualize comparison
            st.markdown("### 📈 Visual Comparison")
            fig, ax = plt.subplots(figsize=(12, 6))
            x = np.arange(len(comparison_df))
            width = 0.2
            
            ax.bar(x - 1.5*width, comparison_df['Accuracy'], width, label='Accuracy', color='#FF6B6B')
            ax.bar(x - 0.5*width, comparison_df['Precision'], width, label='Precision', color='#4ECDC4')
            ax.bar(x + 0.5*width, comparison_df['Recall'], width, label='Recall', color='#45B7D1')
            ax.bar(x + 1.5*width, comparison_df['F1-Score'], width, label='F1-Score', color='#96CEB4')
            
            ax.set_xlabel('Models', fontsize=12, fontweight='bold')
            ax.set_ylabel('Score', fontsize=12, fontweight='bold')
            ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(comparison_df['Model'], rotation=45, ha='right')
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            
            # Best model details
            st.markdown("### 🏆 Best Model Details")
            best_name = st.session_state.best_model_name
            best_info = results[best_name]
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("🎯 Accuracy", f"{best_info['accuracy']:.4f}")
            col2.metric("🎪 Precision", f"{best_info['precision']:.4f}")
            col3.metric("🔄 Recall", f"{best_info['recall']:.4f}")
            col4.metric("📊 F1-Score", f"{best_info['f1_score']:.4f}")
            
            st.markdown(f"**Best Hyperparameters:**")
            st.json(best_info['best_params'])

# Prediction Page
elif page == "🔮 Prediction":
    st.markdown("## 🔮 Make Predictions")
    
    # Check if model exists
    if not os.path.exists('models/best_model.joblib'):
        st.warning("⚠️ No trained model found! Please train the models first.")
    else:
        # Load model
        try:
            model, scaler, metadata = load_saved_model()
            st.success(f"✅ Loaded: **{metadata['model_name']}** (Accuracy: {metadata['metrics']['accuracy']:.4f})")
            
            st.markdown("---")
            st.markdown("### 🎛️ Input Features")
            st.info("💡 Adjust the sliders or use the preset examples below")
            
            # Load data for reference values
            if not st.session_state.data_loaded:
                df, feature_names, target_names = load_data()
                st.session_state.df = df
                st.session_state.feature_names = feature_names
                st.session_state.target_names = target_names
                st.session_state.data_loaded = True
            
            df = st.session_state.df
            feature_names = st.session_state.feature_names
            
            # Preset examples
            st.markdown("#### 📋 Quick Presets")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("🟢 Benign Sample", use_container_width=True):
                    benign_sample = df[df['target'] == 1].iloc[0].drop('target')
                    st.session_state.preset_values = benign_sample.values
                    st.rerun()
            
            with col2:
                if st.button("🔴 Malignant Sample", use_container_width=True):
                    malignant_sample = df[df['target'] == 0].iloc[0].drop('target')
                    st.session_state.preset_values = malignant_sample.values
                    st.rerun()
            
            with col3:
                if st.button("🔄 Random Sample", use_container_width=True):
                    random_sample = df.sample(1).iloc[0].drop('target')
                    st.session_state.preset_values = random_sample.values
                    st.rerun()
            
            st.markdown("---")
            st.markdown("#### 🎚️ Feature Inputs (Top 10 Important Features)")
            
            # Get preset values if available
            preset = st.session_state.get('preset_values', None)
            
            # Create input fields for top 10 features
            input_values = []
            cols = st.columns(2)
            
            for i in range(10):
                with cols[i % 2]:
                    feature = feature_names[i]
                    min_val = float(df[feature].min())
                    max_val = float(df[feature].max())
                    mean_val = float(df[feature].mean())
                    
                    default_val = float(preset[i]) if preset is not None else mean_val
                    
                    value = st.slider(
                        f"{feature[:30]}",
                        min_value=min_val,
                        max_value=max_val,
                        value=default_val,
                        key=f"feature_{i}"
                    )
                    input_values.append(value)
            
            # Add mean values for remaining features
            for i in range(10, 30):
                if preset is not None:
                    input_values.append(float(preset[i]))
                else:
                    input_values.append(float(df[feature_names[i]].mean()))
            
            st.markdown("---")
            
            # Predict button
            if st.button("🎯 Predict", use_container_width=True, type="primary"):
                with st.spinner("🔮 Making prediction..."):
                    # Prepare input
                    input_array = np.array(input_values).reshape(1, -1)
                    input_scaled = scaler.transform(input_array)
                    
                    # Make prediction
                    prediction = model.predict(input_scaled)[0]
                    prediction_proba = model.predict_proba(input_scaled)[0] if hasattr(model, 'predict_proba') else None
                    
                    time.sleep(0.5)
                    
                    # Display result
                    st.markdown("### 🎊 Prediction Result")
                    
                    if prediction == 1:
                        st.success("## ✅ BENIGN (Non-cancerous)")
                        st.markdown("""
                        <div class="success-box">
                        <h3 style="color: #155724;">Good News! 🎉</h3>
                        <p style="color: black;">The tumor is predicted to be <strong>benign</strong> (non-cancerous).</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.error("## ⚠️ MALIGNANT (Cancerous)")
                        st.markdown("""
                        <div style="background-color: #f8d7da; border: 1px solid #f5c6cb; border-radius: 5px; padding: 1rem; margin: 1rem 0;">
                        <h3 style="color: #721c24;">Attention Required ⚠️</h3>
                        <p style="color: black;">The tumor is predicted to be <strong>malignant</strong> (cancerous). Please consult a healthcare professional.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    if prediction_proba is not None:
                        st.markdown("### 📊 Confidence Scores")
                        col1, col2 = st.columns(2)
                        col1.metric("Malignant Probability", f"{prediction_proba[0]:.2%}")
                        col2.metric("Benign Probability", f"{prediction_proba[1]:.2%}")
                        
                        # Confidence bar
                        fig, ax = plt.subplots(figsize=(10, 2))
                        ax.barh([''], [prediction_proba[1]], color='#4ECDC4', label='Benign')
                        ax.barh([''], [prediction_proba[0]], left=[prediction_proba[1]], color='#FF6B6B', label='Malignant')
                        ax.set_xlim(0, 1)
                        ax.set_xlabel('Confidence', fontweight='bold')
                        ax.legend(loc='upper right')
                        ax.set_yticks([])
                        plt.tight_layout()
                        st.pyplot(fig)
                    
                    st.balloons()
        
        except Exception as e:
            st.error(f"❌ Error loading model: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #7f8c8d; padding: 2rem 0;">
    <p>🎗️ Breast Cancer Detection ML Project | Built with ❤️ using Streamlit</p>
    <p style="font-size: 0.9rem;">⚠️ Disclaimer: This is a demonstration project. Always consult healthcare professionals for medical decisions.</p>
</div>
""", unsafe_allow_html=True)
