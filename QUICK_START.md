# Telco Customer Churn Prediction - Quick Start Guide

## Project Setup Instructions

### Step 0: Prerequisites
- Python 3.8 or higher installed
- pip (Python package manager)
- Git (for version control)
- Kaggle API key (optional, for downloading data)

---

## Step 1: Create Virtual Environment (Recommended)

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** This may take 5-10 minutes depending on your internet connection.

---

## Step 3: Prepare Dataset

The dataset file should be placed at: `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

If you don't have it yet, download from:
- [Kaggle: Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

---

## Step 4: Explore the Project Structure

```
Churn project/
├── data/                          # Dataset storage
├── notebooks/                     # Jupyter notebooks for each phase
│   ├── 1_EDA_Analysis.ipynb      # Exploratory Data Analysis
│   ├── 2_Data_Preprocessing.ipynb # Data cleaning & scaling
│   ├── 3_Model_Development.ipynb  # Model training (6 algorithms)
│   ├── 4_Model_Comparison.ipynb   # Performance comparison
│   └── 5_Hyperparameter_Tuning.ipynb  # Model optimization
├── models/                        # Serialized trained models
├── visuals/                       # Generated charts & plots
├── app.py                         # Streamlit dashboard
├── utils.py                       # Helper functions
├── requirements.txt               # Project dependencies
└── README.md                      # Full documentation
```

---

## Step 5: Run the Streamlit Dashboard

```bash
streamlit run app.py
```

Your dashboard will open at: `http://localhost:8501`

---

## Step 6: Run Jupyter Notebooks (Optional)

For detailed analysis and model development:

```bash
jupyter notebook
```

Then open the notebooks in this order:
1. `notebooks/1_EDA_Analysis.ipynb` - Understand the data
2. `notebooks/2_Data_Preprocessing.ipynb` - Prepare data for modeling
3. `notebooks/3_Model_Development.ipynb` - Train 6 different models
4. `notebooks/4_Model_Comparison.ipynb` - Compare model performance
5. `notebooks/5_Hyperparameter_Tuning.ipynb` - Optimize best models

---

## Dashboard Features

### 🏠 Home Page
- Project overview
- Business problem statement
- Key statistics

### 📊 Dataset Explorer
- Browse raw data
- View column profiles
- Check missing values

### 📈 EDA Dashboard
- Distribution analysis
- Churn patterns
- Correlation heatmaps

### 🤖 Model Training
- Training interface
- Real-time metrics
- Performance tracking

### 🔄 Model Comparison
- Performance leaderboard
- ROC curves comparison
- Feature importance

### 🎯 Prediction System
- Interactive prediction form
- Real-time churn risk assessment
- Confidence scores

---

## Project Workflow

```
┌─────────────────────────────────────────────────────────────┐
│ 1. DATA LOADING & EXPLORATION (Notebook 1)                  │
│    └─> Understand dataset characteristics                    │
│                                                              │
│ 2. DATA PREPROCESSING (Notebook 2)                           │
│    └─> Clean, scale, and prepare data                        │
│                                                              │
│ 3. MODEL DEVELOPMENT (Notebook 3)                            │
│    └─> Train 6 different algorithms                          │
│    ├─> Logistic Regression                                   │
│    ├─> Decision Tree                                         │
│    ├─> Random Forest                                         │
│    ├─> KNN                                                   │
│    ├─> SVM                                                   │
│    └─> XGBoost                                               │
│                                                              │
│ 4. MODEL COMPARISON (Notebook 4)                             │
│    └─> Evaluate & compare performance                        │
│                                                              │
│ 5. OPTIMIZATION (Notebook 5)                                 │
│    └─> Tune best models for production                       │
│                                                              │
│ 6. DEPLOYMENT (app.py)                                       │
│    └─> Interactive Streamlit dashboard                       │
└─────────────────────────────────────────────────────────────┘
```

---

## Key Metrics Explained

| Metric | Meaning | Use Case |
|--------|---------|----------|
| **Accuracy** | Overall correctness | Balanced datasets |
| **Precision** | True positives / All positives | Minimize false alarms |
| **Recall** | True positives / All actual positives | Catch all churners |
| **F1 Score** | Harmonic mean of precision & recall | Balanced measure |
| **ROC-AUC** | Ability to distinguish classes | Imbalanced data |

---

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'streamlit'"
**Solution:** 
```bash
pip install streamlit
```

### Issue: "No such file or directory: 'data/WA_Fn-UseC_-Telco-Customer-Churn.csv'"
**Solution:** 
- Download dataset from Kaggle
- Place in `data/` folder
- Ensure filename matches exactly

### Issue: "ImportError: cannot import name 'XGBClassifier'"
**Solution:**
```bash
pip install xgboost
```

### Issue: Jupyter notebook not found
**Solution:**
```bash
pip install jupyter
```

---

## Next Steps

1. **Understand the Business Problem**
   - Review the EDA dashboards
   - Identify key churn drivers
   - Understand business context

2. **Explore the Data**
   - Run EDA notebook
   - Visualize relationships
   - Note patterns and anomalies

3. **Build & Compare Models**
   - Execute model development notebook
   - Analyze model predictions
   - Select champion model

4. **Optimize & Tune**
   - Fine-tune best performers
   - Run hyperparameter optimization
   - Prepare for deployment

5. **Deploy & Monitor**
   - Use Streamlit dashboard
   - Make predictions on new data
   - Monitor performance metrics

---

## Resources

- [Scikit-learn Documentation](https://scikit-learn.org)
- [Streamlit Documentation](https://docs.streamlit.io)
- [XGBoost Tutorials](https://xgboost.readthedocs.io)
- [Kaggle Telco Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

---

## Support & Contributing

For issues or questions:
1. Check the README.md for detailed documentation
2. Review notebook comments and markdown cells
3. Examine the utils.py file for utility functions

---

**Last Updated:** June 2024
**Project Status:** ✅ Ready for Production
