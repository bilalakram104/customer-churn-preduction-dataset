"""
Utility functions for Telco Customer Churn Prediction Project
Includes data preprocessing, model evaluation, and visualization helpers
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, roc_auc_score,
    precision_score, recall_score, f1_score, accuracy_score
)
import pickle
import joblib


def load_data(filepath):
    """Load and return the dataset"""
    df = pd.read_csv(filepath)
    return df


def display_dataset_info(df):
    """Display basic dataset information"""
    info_dict = {
        'Total Rows': df.shape[0],
        'Total Columns': df.shape[1],
        'Missing Values': df.isnull().sum().sum(),
        'Duplicate Rows': df.duplicated().sum(),
        'Memory Usage (MB)': df.memory_usage(deep=True).sum() / 1024**2
    }
    return info_dict


def identify_data_types(df):
    """Identify and categorize data types"""
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    # Further categorize numerical columns
    continuous_cols = []
    discrete_cols = []
    
    for col in numerical_cols:
        if df[col].nunique() > 10:
            continuous_cols.append(col)
        else:
            discrete_cols.append(col)
    
    return {
        'numerical': numerical_cols,
        'categorical': categorical_cols,
        'continuous': continuous_cols,
        'discrete': discrete_cols
    }


def check_missing_values(df):
    """Check and return missing values report"""
    missing = df.isnull().sum()
    missing_percent = (df.isnull().sum() / len(df)) * 100
    
    missing_df = pd.DataFrame({
        'Missing Count': missing,
        'Percentage': missing_percent
    }).sort_values('Missing Count', ascending=False)
    
    return missing_df[missing_df['Missing Count'] > 0]


def handle_missing_values(df, strategy='drop'):
    """Handle missing values in the dataset"""
    if strategy == 'drop':
        df = df.dropna()
    elif strategy == 'median':
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())
    
    return df


def encode_categorical_features(df, categorical_cols=None):
    """Apply one-hot encoding to categorical features"""
    if categorical_cols is None:
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    # Remove target variable if present
    if 'Churn' in categorical_cols:
        categorical_cols.remove('Churn')
    
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    return df_encoded


def encode_target_variable(df, target_col='Churn'):
    """Encode target variable (binary classification)"""
    if target_col in df.columns:
        df[target_col] = df[target_col].map({'Yes': 1, 'No': 0})
    return df


def scale_features(X_train, X_test, numerical_cols=None):
    """Apply StandardScaler to numerical features"""
    if numerical_cols is None:
        numerical_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    
    scaler = StandardScaler()
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
    
    return X_train, X_test, scaler


def save_model(model, filepath):
    """Save trained model to disk"""
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath):
    """Load trained model from disk"""
    model = joblib.load(filepath)
    print(f"Model loaded from {filepath}")
    return model


def generate_classification_metrics(y_true, y_pred, y_pred_proba=None):
    """Generate comprehensive classification metrics"""
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1 Score': f1_score(y_true, y_pred, zero_division=0)
    }
    
    if y_pred_proba is not None:
        metrics['ROC-AUC'] = roc_auc_score(y_true, y_pred_proba)
    
    return metrics


def plot_confusion_matrix(y_true, y_pred, title='Confusion Matrix'):
    """Plot and display confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    return plt.gcf()


def plot_roc_curve(y_true, y_pred_proba, title='ROC Curve'):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    return plt.gcf()


def get_feature_importance(model, feature_names, top_n=10):
    """Extract feature importance from tree-based models"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        importance_df = pd.DataFrame({
            'Feature': [feature_names[i] for i in indices],
            'Importance': importances[indices]
        })
        return importance_df
    return None
