"""
Main Script - Train Models and Save Best One
"""
from eda import load_data, get_basic_info
from train_models import preprocess_data, train_and_evaluate_models, get_best_model, save_model

def main():
    print("=" * 60)
    print("🎗️ Breast Cancer Detection ML Project")
    print("=" * 60)
    
    # Load data
    print("\n📊 Loading dataset...")
    df, feature_names, target_names = load_data()
    info = get_basic_info(df)
    print(f"✅ Dataset loaded: {info['shape'][0]} samples, {info['shape'][1]-1} features")
    print(f"   Target distribution: {info['target_distribution']}")
    
    # Preprocess data
    print("\n🔄 Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    print(f"✅ Train set: {X_train.shape[0]} samples")
    print(f"   Test set: {X_test.shape[0]} samples")
    
    # Train models
    print("\n🤖 Training 7 classification models with hyperparameter tuning...")
    print("   This may take a few minutes...\n")
    results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    # Display results
    print("\n📊 Model Performance Summary:")
    print("-" * 60)
    for name, result in sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True):
        print(f"{name:25} | Accuracy: {result['accuracy']:.4f}")
    print("-" * 60)
    
    # Get and save best model
    best_model_name, best_model_info = get_best_model(results)
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   Accuracy: {best_model_info['accuracy']:.4f}")
    print(f"   Precision: {best_model_info['precision']:.4f}")
    print(f"   Recall: {best_model_info['recall']:.4f}")
    print(f"   F1-Score: {best_model_info['f1_score']:.4f}")
    
    print("\n💾 Saving best model...")
    save_model(
        best_model_info['model'],
        scaler,
        best_model_name,
        best_model_info,
        best_model_info['best_params']
    )
    
    print("\n✨ Training completed successfully!")
    print("🚀 Run 'streamlit run app.py' to launch the web interface")
    print("=" * 60)

if __name__ == "__main__":
    main()

