# 🎗️ Breast Cancer Detection ML Project

A comprehensive Machine Learning project for breast cancer classification using the Wisconsin Breast Cancer Dataset. This project demonstrates the complete ML pipeline from data exploration to deployment with an interactive Streamlit web interface.

## 📋 Project Overview

This project implements and compares **8 classification algorithms** to predict whether a breast tumor is benign or malignant. The best performing model is saved and deployed via an attractive Streamlit web application.

### ✨ Features

- 📊 **Exploratory Data Analysis (EDA)** - Comprehensive data visualization and statistical analysis
- 🤖 **Multiple ML Models** - Train and compare 8 different algorithms
- 🎯 **Hyperparameter Tuning** - GridSearchCV for optimal model performance
- 📈 **Performance Comparison** - Visual comparison of all models
- 🎨 **Interactive UI** - Beautiful Streamlit interface with light theme
- 🔮 **Real-time Predictions** - Make predictions with preset examples
- 📱 **Responsive Design** - Works on different screen sizes
- 💾 **Model Persistence** - Save and load models using joblib

### 🤖 Classification Algorithms Used

1. **Logistic Regression**
2. **Decision Tree**
3. **Random Forest**
4. **Support Vector Machine (SVM)**
5. **K-Nearest Neighbors (KNN)**
6. **Gradient Boosting**
7. **AdaBoost**
8. **Naive Bayes**

## 📊 Dataset

**Breast Cancer Wisconsin Dataset** (from sklearn.datasets)
- **Samples:** 569
- **Features:** 30 numerical features
- **Target:** Binary classification (Benign=1, Malignant=0)
- **Training Time:** Very fast (< 2 minutes on standard CPU)

## 🚀 Quick Start

### 1. Clone the Repository

```bash
cd ml_project
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Train Models (Optional)

```bash
python main.py
```

This will:
- Load the dataset
- Preprocess and split data
- Train 8 models with hyperparameter tuning
- Compare performances
- Save the best model to `models/`

### 4. Run the Streamlit App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📁 Project Structure

```
ml_project/
├── app.py                 # Streamlit web application
├── main.py               # Training script
├── eda.py                # EDA functions
├── train_models.py       # Model training and evaluation
├── requirements.txt      # Python dependencies
├── README.md            # Project documentation
├── models/              # Saved models directory
│   ├── best_model.joblib
│   ├── scaler.joblib
│   └── metadata.json
└── __pycache__/         # Python cache
```

## 🎨 Streamlit App Features

### 🏠 Home Page
- Project overview and introduction
- Quick start guide
- Dataset loading functionality

### 📈 EDA Section
- Dataset overview with key statistics
- Target distribution visualization
- Statistical summaries
- Correlation matrix heatmap

### 🤖 Train Models Section
- Configure training parameters (test size, random state)
- Train all 8 models with one click
- Real-time progress tracking
- Performance comparison table and charts
- Best model selection and saving

### 🔮 Prediction Section
- Interactive input sliders for features
- Quick preset examples (Benign/Malignant/Random)
- Real-time prediction with confidence scores
- Visual confidence display
- Responsive design

## 📊 Model Performance

After training, you can expect accuracies around:
- Logistic Regression: ~96%
- Decision Tree: ~93%
- Random Forest: ~96%
- SVM: ~97%
- KNN: ~95%
- Gradient Boosting: ~96%
- AdaBoost: ~96%

*Note: Actual results may vary due to random state and hyperparameter tuning*

## 🎯 Usage Examples

### Training Models Programmatically

```python
from eda import load_data
from train_models import preprocess_data, train_and_evaluate_models, get_best_model, save_model

# Load data
df, feature_names, target_names = load_data()

# Preprocess
X_train, X_test, y_train, y_test, scaler = preprocess_data(df)

# Train models
results = train_and_evaluate_models(X_train, X_test, y_train, y_test)

# Save best model
best_model_name, best_model_info = get_best_model(results)
save_model(best_model_info['model'], scaler, best_model_name, 
           best_model_info, best_model_info['best_params'])
```

### Making Predictions

```python
from train_models import load_saved_model
import numpy as np

# Load model
model, scaler, metadata = load_saved_model()

# Prepare input (30 features)
input_data = np.array([...])  # Your 30 feature values
input_scaled = scaler.transform(input_data.reshape(1, -1))

# Predict
prediction = model.predict(input_scaled)
probability = model.predict_proba(input_scaled)

print(f"Prediction: {'Benign' if prediction[0] == 1 else 'Malignant'}")
print(f"Confidence: {max(probability[0]):.2%}")
```

## 🛠️ Technologies Used

- **Python 3.x**
- **Streamlit** - Web application framework
- **Scikit-learn** - Machine learning library
- **Pandas** - Data manipulation
- **Matplotlib & Seaborn** - Data visualization
- **NumPy** - Numerical computing
- **Joblib** - Model serialization

## 📝 Requirements

```
streamlit>=1.0
pandas
scikit-learn
matplotlib
seaborn
joblib
numpy
```

## 🎨 UI Features

- **Light Theme** - Clean and professional design
- **Smooth Animations** - Button hovers and transitions
- **Color Scheme:**
  - Primary: #4ECDC4 (Teal)
  - Accent: #FF6B6B (Coral)
  - Background: #f8f9fa (Light gray)
- **Responsive Layout** - Works on desktop, tablet, and mobile
- **Interactive Elements** - Sliders, buttons, and presets
- **Visual Feedback** - Progress bars, balloons, and status messages

## 🚀 Deployment

This app is ready for deployment on:

- **Streamlit Cloud** (Recommended)
  ```bash
  # Push to GitHub and connect via streamlit.io
  ```

- **Heroku**
  ```bash
  # Add Procfile and deploy
  ```

- **Docker**
  ```bash
  # Create Dockerfile and deploy
  ```

## ⚠️ Disclaimer

This is a **demonstration project** for educational purposes. The predictions should not be used as a substitute for professional medical diagnosis. Always consult qualified healthcare professionals for medical decisions.

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

## 🙏 Acknowledgments

- Dataset: Wisconsin Breast Cancer Dataset (UCI Machine Learning Repository)
- Framework: Streamlit team for the amazing framework
- Libraries: Scikit-learn contributors

---

**Made with ❤️ for ML enthusiasts**

