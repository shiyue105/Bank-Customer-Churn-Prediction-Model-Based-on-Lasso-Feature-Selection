# Bank Customer Churn Prediction Using Lasso Feature Selection and Logistic Regression

## 1. Project Overview

Customer churn is a critical challenge for financial institutions, as losing existing customers can negatively affect revenue and long-term customer relationships.

This project develops a customer churn prediction model using **Lasso (L1 regularization) and Logistic Regression**. Lasso is employed to identify the most relevant features from a high-dimensional dataset, reducing model complexity and mitigating potential overfitting. The selected features are subsequently used to build a logistic regression classifier to predict whether a bank customer is likely to leave.

The project also examines the relationships between customer characteristics and churn behavior, providing data-driven insights for customer retention strategies.

## 2. Dataset

- **Source:** [Kaggle – Bank Churners Dataset](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers)
- **Dataset:** Bank customer credit card information
- **Features:** 23 original variables
- **Target Variable:** `Attrition_Flag`
  - `1`: Attrited Customer
  - `0`: Existing Customer

The dataset contains demographic information, financial characteristics, credit card usage patterns, and customer relationship information.

## 3. Methodology

The project follows a feature selection and classification pipeline.

### Step 1: Data Preprocessing

- Remove irrelevant variables, such as customer IDs.
- Convert categorical variables into dummy variables.
- Encode the target variable as a binary classification label.
- Split the dataset into training and testing sets (70% training, 30% testing).

### Step 2: Lasso Feature Selection

Apply Lasso regression with L1 regularization to identify important predictors.

The optimal regularization parameter is determined using K-fold cross-validation with `cv.glmnet()`.

The L1 penalty encourages sparse coefficients, effectively eliminating less relevant features.

### Step 3: Logistic Regression

Build a logistic regression model using the features selected by Lasso.

The model estimates the probability of customer churn:

\[
P(Y=1|X)=\frac{1}{1+e^{-(\beta_0+\beta^TX)}}
\]

A classification threshold of 0.5 is applied to generate binary predictions.

### Step 4: Model Evaluation

Evaluate the model using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC Curve
- Area Under the ROC Curve (AUC)

## 4. Experimental Results

### Selected Features

Lasso identifies important predictors, including:

- Gender
- Dependent Count
- Marital Status
- Income Category
- Card Category
- Total Relationship Count
- Months Inactive
- Contacts Count
- Total Revolving Balance
- Total Transaction Amount
- Total Transaction Count

### Classification Performance

| Metric | Result |
|---|---:|
| Accuracy | 90.26% |
| Precision | 76.15% |
| Recall | 58.79% |
| F1-score | 66.35% |
| ROC-AUC | 0.9229 |

The model achieves an AUC of 0.9229, indicating strong discriminative ability in distinguishing customers who churn from those who remain.

## 5. Business Insights

Based on the logistic regression coefficients and selected features, several customer retention strategies can be considered:

- **Family-oriented customers:** Explore family-oriented financial products and services.
- **Single customers:** Consider personalized financial planning services.
- **Gold card customers:** Monitor customer satisfaction and improve retention services.
- **Inactive customers:** Implement targeted communication and engagement campaigns.

These insights demonstrate how statistical modeling can support data-driven customer relationship management.

## 6. Technologies & Tools

- **R**
- `glmnet` – Lasso regularization and feature selection
- `tidyverse` – Data manipulation
- `pROC` – ROC curve and AUC evaluation
- Logistic Regression
- Statistical Hypothesis and Model Evaluation

**Course:** MATH 3710 – Statistical Data Analysis  
**Project Date:** May 2025
