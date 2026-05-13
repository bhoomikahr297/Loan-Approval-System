import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
import os
import warnings
warnings.filterwarnings('ignore')


def get_output_dir():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(project_root, 'outputs')
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def get_models():
    """Return a dictionary of ML models to train."""
    return {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        'Naive Bayes': GaussianNB(),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42)
    }


def train_and_evaluate(X_train, X_test, y_train, y_test):
    """
    Train all models and evaluate their performance.
    
    Returns:
        dict: Results for each model with metrics and trained model
    """
    models = get_models()
    results = {}
    
    print("=" * 60)
    print("  MODEL TRAINING & EVALUATION")
    print("=" * 60)
    
    for name, model in models.items():
        print(f"\n{'-' * 50}")
        print(f"  Training: {name}")
        print(f"{'-' * 50}")
        
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1,
            'confusion_matrix': cm,
            'y_pred': y_pred
        }
        
        print(f"  Accuracy:  {acc*100:.2f}%")
        print(f"  Precision: {prec*100:.2f}%")
        print(f"  Recall:    {rec*100:.2f}%")
        print(f"  F1-Score:  {f1*100:.2f}%")
        print(f"\n  Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Rejected', 'Approved']))
    
    return results


def plot_confusion_matrices(results, y_test):
    """Plot confusion matrices for all models."""
    n_models = len(results)
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('Confusion Matrices — All Models', fontsize=16, fontweight='bold')
    
    for idx, (name, res) in enumerate(results.items()):
        row, col = idx // 3, idx % 3
        ax = axes[row][col]
        
        cm = res['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Rejected', 'Approved'],
                    yticklabels=['Rejected', 'Approved'],
                    linewidths=1, linecolor='white')
        ax.set_title(f'{name}\nAccuracy: {res["accuracy"]*100:.1f}%', fontweight='bold')
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
    
    # Hide empty subplot
    if n_models < 6:
        axes[1][2].set_visible(False)
    
    plt.tight_layout()
    filepath = os.path.join(get_output_dir(), '09_confusion_matrices.png')
    fig.savefig(filepath, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"\n   Saved: 09_confusion_matrices.png")


def plot_model_comparison(results):
    """Plot model comparison bar chart."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    model_names = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    colors = ['#3498db', '#2ecc71', '#e67e22', '#9b59b6']
    
    x = np.arange(len(model_names))
    width = 0.18
    
    for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, colors)):
        values = [results[m][metric] * 100 for m in model_names]
        bars = ax.bar(x + i * width, values, width, label=label, color=color, edgecolor='white')
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=7, fontweight='bold')
    
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xlabel('Model')
    ax.set_ylabel('Score (%)')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(model_names, rotation=15, ha='right')
    ax.legend(loc='lower right')
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    filepath = os.path.join(get_output_dir(), '10_model_comparison.png')
    fig.savefig(filepath, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"   Saved: 10_model_comparison.png")


def plot_feature_importance(results, feature_names):
    """Plot feature importance from Random Forest."""
    rf_model = results['Random Forest']['model']
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    top_n = min(15, len(feature_names))
    top_indices = indices[:top_n]
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))
    bars = ax.barh(range(top_n), importances[top_indices][::-1], color=colors[::-1], edgecolor='white')
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in top_indices][::-1])
    ax.set_title('Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Importance Score')
    
    for bar, val in zip(bars, importances[top_indices][::-1]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2.,
                f'{val:.3f}', ha='left', va='center', fontsize=9)
    
    plt.tight_layout()
    filepath = os.path.join(get_output_dir(), '11_feature_importance.png')
    fig.savefig(filepath, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"   Saved: 11_feature_importance.png")


def print_best_model(results):
    """Print the best performing model."""
    best_name = max(results, key=lambda x: results[x]['accuracy'])
    best = results[best_name]
    
    print(f"\n{'=' * 60}")
    print(f"  BEST MODEL: {best_name}")
    print(f"{'=' * 60}")
    print(f"  Accuracy:  {best['accuracy']*100:.2f}%")
    print(f"  Precision: {best['precision']*100:.2f}%")
    print(f"  Recall:    {best['recall']*100:.2f}%")
    print(f"  F1-Score:  {best['f1_score']*100:.2f}%")
    print(f"{'=' * 60}")
    
    return best_name


def save_results_summary(results):
    """Save results summary to a text file."""
    output_dir = get_output_dir()
    filepath = os.path.join(output_dir, 'model_results_summary.txt')
    
    with open(filepath, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("  LOAN APPROVAL PREDICTION - MODEL RESULTS SUMMARY\n")
        f.write("=" * 60 + "\n\n")
        
        for name, res in results.items():
            f.write(f"Model: {name}\n")
            f.write(f"  Accuracy:  {res['accuracy']*100:.2f}%\n")
            f.write(f"  Precision: {res['precision']*100:.2f}%\n")
            f.write(f"  Recall:    {res['recall']*100:.2f}%\n")
            f.write(f"  F1-Score:  {res['f1_score']*100:.2f}%\n")
            f.write(f"  Confusion Matrix:\n{res['confusion_matrix']}\n\n")
        
        best_name = max(results, key=lambda x: results[x]['accuracy'])
        f.write(f"\nBEST MODEL: {best_name} ({results[best_name]['accuracy']*100:.2f}%)\n")
    
    print(f"   Saved: model_results_summary.txt")


def run_training_pipeline(X_train, X_test, y_train, y_test, feature_names):
    """Run the complete model training pipeline."""
    # Train and evaluate all models
    results = train_and_evaluate(X_train, X_test, y_train, y_test)
    
    # Generate plots
    print(f"\n   Generating evaluation plots...\n")
    plot_confusion_matrices(results, y_test)
    plot_model_comparison(results)
    plot_feature_importance(results, feature_names)
    
    # Save summary
    save_results_summary(results)
    
    # Print best model
    best_name = print_best_model(results)
    
    return results, best_name


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from data_preprocessing import full_preprocessing_pipeline
    
    X_train, X_test, y_train, y_test, scaler, feature_names, df = full_preprocessing_pipeline()
    results, best_name = run_training_pipeline(X_train, X_test, y_train, y_test, feature_names)