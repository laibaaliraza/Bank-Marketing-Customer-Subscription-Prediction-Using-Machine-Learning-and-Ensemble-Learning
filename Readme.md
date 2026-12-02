# Bank Telemarketing Subscription Prediction
### A Reproduction Study Using Ensemble Learning Models

**Course:** CL3001 – Machine Learning Lab  
**Institution:** FAST-NUCES, Faisalabad Campus

**Project Members:**
- Laiba Ali Raza (24F-0040)
- www.linkedin.com/in/laiba-ali-raza-980657327

- Khishar Fatima (24F-0024)
- www.linkedin.com/in/khishar-fatima-02276321b

---

## 1. Project Overview

This project focuses on predicting whether a customer will subscribe to a bank term deposit as a result of a telemarketing campaign.

It is based on the research paper:

**"Predicting Customer Subscription in Bank Telemarketing Campaigns Using Ensemble Learning Models" (Peter et al., 2025).**

The project implements and evaluates five ensemble learning algorithms and compares their performance using multiple classification evaluation metrics.

The primary objective is to investigate how ensemble learning techniques can improve customer subscription prediction and support more effective bank marketing campaigns.

## 2. Problem Statement

Banks conduct telemarketing campaigns to promote financial products such as term deposits. Contacting customers who are unlikely to subscribe can waste time and resources.

This project addresses the problem by developing machine learning classification models that predict whether a customer will subscribe to a term deposit.

The target variable is:

- `yes` – Customer subscribed.
- `no` – Customer did not subscribe.

This is a binary classification problem.

## 3. Dataset Description

The project uses the **UCI Bank Marketing Dataset**, specifically:

`bank-additional-full.csv`

Dataset characteristics:

| Attribute | Description |
|---|---|
| Total records | 41,188 |
| Input features | 20 |
| Target variable | y |
| Problem type | Binary Classification |
| Positive class | yes |
| Negative class | no |

The dataset contains customer information, campaign details, contact information, and economic indicators.

Some important economic features include:

- `emp.var.rate`
- `cons.price.idx`
- `cons.conf.idx`
- `euribor3m`
- `nr.employed`

**Dataset source:**  
https://archive.ics.uci.edu/dataset/222/bank+marketing

## 4. Machine Learning Algorithms

Five ensemble learning approaches are implemented:

### 1. Random Forest
Combines multiple decision trees and aggregates their predictions to improve classification performance and reduce overfitting.

### 2. Bagging
Uses multiple independently trained models on bootstrap samples and combines their predictions.

### 3. Gradient Boosting
Builds models sequentially, where each new model attempts to correct the errors made by previous models.

### 4. AdaBoost
Combines weak learners by assigning greater importance to incorrectly classified training examples.

### 5. Stacking
Combines multiple base learning models using a final estimator.

The Stacking architecture used in this project consists of:

**Base Models:**
- Random Forest
- Bagging
- Gradient Boosting
- AdaBoost

**Meta Model:**
- Logistic Regression

The final Logistic Regression model learns how to combine the predictions of the base models.

## 5. Data Preprocessing

The following preprocessing techniques are applied:

1. Load the dataset using Pandas.
2. Replace the `unknown` category values with missing values.
3. Separate input features and target variable.
4. Convert target labels:
   - `no = 0`
   - `yes = 1`
5. Handle numerical missing values using median imputation.
6. Handle categorical missing values using most-frequent imputation.
7. Apply One-Hot Encoding to categorical features.
8. Apply StandardScaler to numerical features.

A `ColumnTransformer` and Scikit-learn pipelines are used to keep preprocessing within the model training workflow and prevent information leakage from the holdout test set.

## 6. Experimental Methodology

The project follows these steps:

1. Dataset loading and validation.
2. Exploratory Data Analysis (EDA).
3. Data preprocessing.
4. Stratified train-test splitting.
5. Implementation of five ensemble learning models.
6. Model training and evaluation.
7. Confusion matrix and ROC curve analysis.
8. Stratified 5-fold cross-validation.
9. Hyperparameter tuning using GridSearchCV.
10. Comparison with published research results.
11. Three-seed experiment for Stacking.
12. Feature importance analysis.
13. Saving experimental results.

### Train-Test Split

The dataset is divided into:

- 80% Training Data
- 20% Testing Data

The experiment uses stratified splitting with `random_state=42` to maintain the approximate distribution of target classes.

### Cross-Validation

Stratified 5-Fold Cross-Validation is used to evaluate model performance across different training and validation folds.

### Hyperparameter Tuning

GridSearchCV with stratified 5-fold cross-validation is used to explore selected hyperparameter combinations for all five models.

The best configurations are evaluated on the separate holdout test set.

## 7. Evaluation Metrics

The following seven evaluation metrics are used:

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall correct predictions. |
| Precision | Measures how many predicted positive cases are actually positive. |
| Recall | Measures how many actual positive cases are correctly identified. |
| F1-Score | Harmonic mean of precision and recall. |
| ROC-AUC | Measures the model's ability to distinguish between classes. |
| MCC | Measures classification quality while considering all confusion matrix outcomes. |
| Cohen's Kappa | Measures agreement between predicted and actual classifications while accounting for chance agreement. |

Because the dataset is imbalanced, accuracy alone is not sufficient to evaluate model performance.

## 8. Project Results

According to the supplied experimental results, **Bagging** was selected as the best model based on its holdout F1-score, with ROC-AUC used as the tie-breaker.

### Best Model: Bagging

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 0.9195 |
| Precision | 0.6723 |
| Recall | 0.5571 |
| F1-Score | 0.6093 |
| ROC-AUC | 0.9505 |
| MCC | 0.5680 |
| Cohen's Kappa | 0.5649 |

### Research Paper Comparison

The selected research paper reported the following results for its Stacking model:

| Metric | Research Paper |
|---|---:|
| Accuracy | 0.9188 |
| F1-Score | 0.5972 |
| ROC-AUC | 0.9491 |

The project compares its experimental results against the published results.

**Note:** The project uses a reproducible 80/20 holdout experiment alongside 5-fold cross-validation. The exact experimental settings of the original paper are not fully available, so this work is a reproduction study rather than an exact replication.

## 9. Feature Importance

Permutation Importance is used to identify influential features in the selected model.

It measures how much model performance decreases when the values of an individual feature are randomly shuffled.

The notebook also contains an optional SHAP explanation section.

Permutation Importance is the primary feature-ranking method used in this implementation; it is not equivalent to SHAP.

## 10. Technologies and Libraries

The project is implemented using Python and the following libraries:

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Scikit-learn | Machine learning algorithms and evaluation |
| Jupyter Notebook | Interactive development and experimentation |
| SHAP | Optional model explainability |

## 11. Project Structure

```text
ML_Project/
│
├── bank-additional-full.csv
│
├── MLproject.ipynb
│
├── Bank_Marketing_Report_.docx
│
├── README.md
│
└── results csv/
    │
    ├── cross_validation_results.xls
    ├── feature_importance.xls
    ├── holdout_results.xls
    ├── paper_comparison.xls
    ├── three_seed_results.xls
    └── tuned_model_results.xls
```

### File Descriptions

- **bank-additional-full.csv:** Dataset used for model training and testing.
- **MLproject.ipynb:** Main Jupyter Notebook containing preprocessing, model implementation, training, evaluation, visualizations, and experiments.
- **Bank_Marketing_Report_.docx:** Detailed academic project report.
- **results csv/:** Experimental result tables, including holdout performance, cross-validation, feature importance, paper comparison, three-seed experiments, and tuned model results.
- **README.md:** Project documentation and execution instructions.

## 12. Installation and Setup

### Prerequisites

- Python 3.10 or later recommended.
- Jupyter Notebook or JupyterLab.
- pip package manager.

### Step 1: Download or Extract the Project

Extract the ZIP file into your desired directory.

Open the extracted `ML_Project` folder in VS Code or your preferred IDE.

### Step 2: Create a Virtual Environment (Recommended)

Open the terminal inside the project directory and execute:

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```powershell
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 3: Install Required Libraries

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

For optional SHAP explanations:

```bash
pip install shap
```

### Step 4: Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
MLproject.ipynb
```

### Step 5: Run the Project

Execute the notebook cells sequentially, starting from the first cell.

Ensure that `bank-additional-full.csv` is in the same directory as the notebook.

The notebook will perform:

- Dataset loading and exploration.
- Data preprocessing.
- Model training.
- Model evaluation.
- Cross-validation.
- Hyperparameter tuning.
- Model comparison.
- Feature importance analysis.
- Result generation.

## 13. Generated Outputs

After executing the notebook, the following CSV result files are generated:

- `holdout_results.csv`
- `cross_validation_results.csv`
- `paper_comparison.csv`
- `three_seed_results.csv`
- `feature_importance.csv`
- `tuned_model_results.csv`

These files contain the numerical results used for analysis and reporting.

## 14. Limitations

- Exact reproduction of the original research paper is not possible because all implementation details and parameter settings are not publicly specified in the paper.
- The main holdout evaluation uses one random seed.
- The three-seed experiment is limited to the Stacking model.
- The dataset contains imbalanced target classes.
- Permutation Importance is used instead of SHAP as the primary feature importance technique.
- The `duration` feature records call duration, which is only known after the call. Therefore, it limits the use of this model for genuine pre-call prediction.
- The dataset represents historical bank marketing campaigns and may not reflect current customer behaviour.

## 15. Future Improvements

Potential improvements include:

- Experimenting with additional random seeds.
- Evaluating class-weighted models and resampling techniques.
- Performing a more extensive hyperparameter search.
- Using SHAP for more detailed model explanations.
- Evaluating the models without the `duration` feature for pre-call prediction.
- Testing the models on newer or independent datasets.

## 16. Research References

1. Peter et al. (2025). *Predicting customer subscription in bank telemarketing campaigns using ensemble learning models.* Machine Learning with Applications, 19, 100618.  
   https://doi.org/10.1016/j.mlwa.2025.100618

2. Moro, S., Cortez, P., and Rita, P. (2014). *A data-driven approach to predict the success of bank telemarketing.* Decision Support Systems, 62, 22–31.

3. UCI Machine Learning Repository. *Bank Marketing Dataset.*  
   https://archive.ics.uci.edu/dataset/222/bank+marketing

4. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.

---

## 17. Conclusion

This project demonstrates the application of ensemble learning techniques to a real-world bank telemarketing classification problem.

Five ensemble algorithms were implemented and evaluated using multiple performance metrics, cross-validation, and hyperparameter tuning.

Based on the supplied holdout results, Bagging achieved the highest F1-score of 0.6093 and was selected as the best-performing model according to the project's selection criteria.

The project highlights the importance of ensemble learning, proper preprocessing, model evaluation, and explainability when developing machine learning solutions for imbalanced classification problems.
