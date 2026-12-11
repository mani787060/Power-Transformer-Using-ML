# Power Transformer in Machine Learning

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-PowerTransformer-orange)
![Domain](https://img.shields.io/badge/Domain-Feature%20Engineering-green)
![Dataset](https://img.shields.io/badge/Dataset-Concrete%20Compressive%20Strength-lightgrey)

A practical machine learning project demonstrating how **Scikit-learn's `PowerTransformer`** can reduce feature skewness, stabilize variance, and make numerical distributions more Gaussian-like.

The project explores two transformation techniques — **Box-Cox and Yeo-Johnson** — using the Concrete Compressive Strength dataset. It also compares Linear Regression performance on raw and transformed features.

---

## Project Overview

Many real-world datasets contain numerical features with skewed distributions, heavy tails, and different variance patterns. These characteristics can affect statistical analysis and the performance of models that are sensitive to feature distributions.

This project demonstrates how power transformations can help reshape numerical features into more symmetric distributions.

Using Scikit-learn's `PowerTransformer`, the notebook covers:

- Understanding feature distributions and skewness.
- Applying Box-Cox and Yeo-Johnson transformations.
- Estimating optimal transformation parameters (\(\lambda\)).
- Comparing feature distributions before and after transformation.
- Evaluating Linear Regression using raw and transformed features.
- Understanding the importance of fitting preprocessing steps without data leakage.

The objective is to understand how power transformations work and evaluate their effect on a regression workflow.

## Dataset: Concrete Compressive Strength

The project uses `concrete_data.csv`, a dataset containing information about concrete mixture ingredients, curing age, and compressive strength.

The dataset contains **1,030 observations and 9 columns**.

### Input features

| Feature | Description |
|---|---|
| Cement | Cement quantity |
| Blast Furnace Slag | Blast furnace slag quantity |
| Fly Ash | Fly ash quantity |
| Water | Water quantity |
| Superplasticizer | Superplasticizer quantity |
| Coarse Aggregate | Coarse aggregate quantity |
| Fine Aggregate | Fine aggregate quantity |
| Age | Concrete curing age |

**Target variable:** `Strength` — concrete compressive strength.

The eight numerical input features are used for the transformation experiments, while `Strength` is used as the regression target.

## PowerTransformer: Core Concept

`PowerTransformer` is a preprocessing tool available in:

```python
from sklearn.preprocessing import PowerTransformer
```

It estimates a power parameter (\(\lambda\)) for each feature using maximum likelihood estimation. The selected transformation helps reduce skewness and stabilize variance.

By default, `PowerTransformer` uses the Yeo-Johnson method and standardizes the transformed features to zero mean and unit variance.

Two transformation methods are explored in this project.

### 1. Box-Cox Transformation

Box-Cox is a power transformation designed for strictly positive values.

Its mathematical definition is:

\[
x^{(\lambda)} =
\begin{cases}
\frac{x^\lambda - 1}{\lambda}, & \lambda \neq 0\\
\ln(x), & \lambda = 0
\end{cases}
\]

**Important characteristics:**
- Requires all input values to be strictly positive.
- Estimates an optimal \(\lambda\) for each feature.
- Can reduce skewness and help stabilize variance.
- Cannot directly process zero or negative values.

In this notebook, a small positive constant is added to the input features before applying Box-Cox because some concrete mixture features contain zeros.

Example:

```python
pt = PowerTransformer(method='box-cox')

X_train_transformed = pt.fit_transform(X_train + 0.00001)
X_test_transformed = pt.transform(X_test + 0.00001)

# Estimated lambda values
pt.lambdas_
```

### 2. Yeo-Johnson Transformation

Yeo-Johnson is a more flexible transformation that supports positive values, zeros, and negative values.

Its main advantage is that it does not require strictly positive input data.

**Important characteristics:**
- Supports zero and negative values.
- Estimates a separate \(\lambda\) for each feature.
- Helps reduce skewness and stabilize variance.
- Is useful for datasets containing zero-valued numerical features.

Example:

```python
pt = PowerTransformer(method='yeo-johnson')

X_train_transformed = pt.fit_transform(X_train)
X_test_transformed = pt.transform(X_test)

# Estimated lambda values
pt.lambdas_
```

The default `PowerTransformer()` configuration also uses Yeo-Johnson.

## Project Workflow

The notebook follows this workflow:

1. **Import Libraries:** Load Pandas, NumPy, Matplotlib, Seaborn, SciPy, and Scikit-learn.
2. **Load Dataset:** Read the Concrete Compressive Strength dataset.
3. **Explore Data:** Inspect dataset dimensions, missing values, descriptive statistics, and feature distributions.
4. **Separate Features and Target:** Use the eight numerical input columns as `X` and `Strength` as `y`.
5. **Train-Test Split:** Split the dataset into training and testing sets.
6. **Baseline Model:** Train Linear Regression on the original features and evaluate its performance.
7. **Apply Box-Cox:** Transform the training and testing features and inspect the estimated lambda values.
8. **Apply Yeo-Johnson:** Repeat the transformation using the method that supports zero-valued features.
9. **Visualize Distributions:** Compare original and transformed feature distributions using plots.
10. **Evaluate Performance:** Compare Linear Regression results using the \(R^2\) score.

## Model Performance Comparison

The notebook includes a Linear Regression experiment using the original features and both power transformation methods.

The following are the test-set \(R^2\) scores recorded in the notebook:

| Approach | Test \(R^2\) Score |
|---|---:|
| Original Features (No Transformation) | 0.6276 |
| Box-Cox Transformation | 0.8055 |
| Yeo-Johnson Transformation | 0.8162 |

These results show that, in this particular experiment, both transformations improved the test-set \(R^2\) score compared with the untransformed baseline.

**Note:** These are results from the notebook's recorded execution, not guaranteed results for every environment or split. A transformation does not necessarily improve every model or dataset.

## Distribution Analysis and Visualization

The notebook uses visualization techniques to understand how power transformations affect numerical features.

The analysis includes:

- Feature distribution plots before transformation.
- Feature distribution plots after Box-Cox transformation.
- Feature distribution plots after Yeo-Johnson transformation.
- Comparison of original and transformed feature distributions.
- Statistical inspection of feature skewness.
- Q-Q plots for examining how closely distributions follow a normal distribution.

These visualizations help understand whether a transformation has reduced skewness and changed the shape of a feature distribution.

## Understanding the Lambda Parameter

The `PowerTransformer` estimates a separate lambda value for each feature.

The lambda parameter determines the power transformation applied to the corresponding feature.

```python
import pandas as pd

lambda_values = pd.DataFrame({
    'Feature': X_train.columns,
    'Lambda': pt.lambdas_
})

print(lambda_values)
```

The estimated lambda values can help explain how the transformation reshapes different features.

## Important Implementation Considerations

- **Box-Cox input restriction:** All values must be strictly positive. A small positive constant is added in the notebook to handle zero-valued features.
- **Yeo-Johnson flexibility:** This method can process zero and negative values without requiring an artificial positive shift.
- **Train-test separation:** Fit the transformer on training data using `fit_transform()` and apply the learned transformation to testing data using `transform()`.
- **Data leakage:** Do not fit the transformer on the complete dataset before cross-validation. The transformation must be fitted independently inside each training fold, preferably through a Scikit-learn `Pipeline`.
- **Model dependency:** Power transformations may help models sensitive to feature distributions, but they are not guaranteed to improve every algorithm.
- **Normality:** A more symmetric distribution does not automatically mean that the feature has become perfectly normally distributed.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | PowerTransformer, Linear Regression, train-test splitting, and evaluation |
| Matplotlib | Data visualization |
| Seaborn | Distribution visualization |
| SciPy | Statistical analysis and Q-Q plots |
| Jupyter Notebook | Interactive experimentation |

## Repository Structure

```text
Power-Transformer-Using-ML/
│
├── Power-Transformer.ipynb
├── concrete_data.csv
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/mani787060/Power-Transformer-Using-ML.git

cd Power-Transformer-Using-ML
```

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy jupyter
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 4. Run the Notebook

Open:

```text
Power-Transformer.ipynb
```

Run the notebook cells sequentially to explore the dataset, apply transformations, visualize feature distributions, and compare regression performance.

## Key Learnings

Through this project, you can understand:

- Why feature distribution matters in machine learning.
- How skewness and variance affect numerical features.
- The difference between Box-Cox and Yeo-Johnson transformations.
- How maximum likelihood estimation is used to estimate lambda values.
- How to apply Scikit-learn preprocessing techniques.
- Why preprocessing must be fitted only on training data.
- How to compare model performance before and after feature transformation.

## Conclusion

Power transformation is a useful feature engineering technique for handling skewed numerical data. This project demonstrates how Box-Cox and Yeo-Johnson transformations can reshape feature distributions and how their impact can be evaluated using Linear Regression.

The main takeaway is that preprocessing should be guided by data analysis and model evaluation rather than applied blindly. Choosing the right transformation and following a leakage-free workflow are essential parts of building reliable machine learning models.

---

**Author:** [Mani Ratan](https://github.com/mani787060)

**GitHub Repository:** [Power-Transformer-Using-ML](https://github.com/mani787060/Power-Transformer-Using-ML)
