

# 📘 **Chapter: Linear Regression — From Basics to Advanced**

Linear Regression is one of the first algorithms every AI engineer must master. It is simple, elegant, powerful, and forms the conceptual foundation for many advanced machine learning models, including logistic regression, SVMs, and even neural networks.

This chapter takes you from **zero to mastery** — covering the concept, mathematics, intuition, coding, model evaluation, optimization, and hands-on implementation using a real dataset.

---

# **1. Introduction to Linear Regression**

Linear Regression is a supervised learning algorithm used to predict a **continuous numeric value**.

Examples:

* Predicting house prices
* Predicting salary
* Predicting temperature
* Forecasting sales

The idea:

> **Fit the best possible straight line (or hyperplane) that represents the relationship between input variables and the target.**

---

# **2. Mathematical Formulation (From Basics)**

A Linear Regression model predicts:

[
\hat{y} = w_1x_1 + w_2x_2 + \dots + w_nx_n + b
]

Where:

* ( x_i ): input features
* ( w_i ): learned weights
* ( b ): bias (intercept)
* ( \hat{y} ): prediction

This equation represents a **linear relationship** between inputs and outputs.

---

# **3. Loss Function — Mean Squared Error**

The algorithm learns weights by minimizing:

[
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y_i})^2
]

Why squared?

* Penalizes large errors heavily
* Smooth gradient
* Convex → guarantees a unique minimum

---

# **4. Optimization Methods**

## **4.1 Normal Equation (Closed-Form Solution)**

[
w = (X^{T}X)^{-1}X^{T}y
]

* Fast for small datasets
* No iterations required

## **4.2 Gradient Descent (Iterative Method)**

Weights are updated as:

[
w := w - \alpha \frac{\partial MSE}{\partial w}
]

Where:

* ( \alpha ): learning rate

Gradient Descent powers not only regression but all deep learning.

---

# **5. Practical Understanding of Parameters**

* **Positive coefficient** → feature increases output
* **Negative coefficient** → feature reduces output
* **Magnitude** → strength of influence

Linear Regression is one of the most interpretable models.

---

# **6. Performance Evaluation Metrics**

## **6.1 RMSE**

[
RMSE = \sqrt{MSE}
]

Easy to interpret because it is in the same units as target.

## **6.2 R² Score**

[
R^2 = 1 - \frac{SS_{res}}{SS_{tot}}
]

Meaning:

* 1 → perfect model
* 0 → no learning
* <0 → worse than average

---

# **7. Full Python Implementation (From Basics to Advanced)**

---

## ✅ **7.1 Import Libraries**

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
```

---

## ✅ **7.2 Load Real Dataset**

We use the **California Housing Dataset.**

```python
from sklearn.datasets import fetch_california_housing

data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['Target'] = data.target

df.head()
```

---

## ✅ **7.3 Split into Train & Test**

```python
x = df.drop('Target', axis=1)
y = df['Target']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)
```

---

## ✅ **7.4 Train Model**

```python
model = LinearRegression()
model.fit(x_train, y_train)
```

---

## ✅ **7.5 Predictions**

```python
y_pred = model.predict(x_test)
```

---

## ✅ **7.6 Evaluation**

```python
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("RMSE:", rmse)
print("R² Score:", r2)
```

---

# **8. Visualization (Graphs for Your Book)**

---

## **8.1 Plot: Actual vs Predicted**

```python
plt.figure(figsize=(7,6))
plt.scatter(y_test, y_pred, alpha=0.7, s=40)
plt.xlabel("Actual Target")
plt.ylabel("Predicted Target")
plt.title("Actual vs Predicted (Linear Regression)")

# Plot 45-degree line
lims = [min(y_test.min(), y_pred.min())-1,
        max(y_test.max(), y_pred.max())+1]
plt.plot(lims, lims, '--')
plt.show()
```

---

## **8.2 Plot: Error Distribution**

```python
errors = y_test - y_pred

plt.figure(figsize=(7,6))
plt.hist(errors, bins=40)
plt.title("Prediction Error Distribution")
plt.xlabel("Error")
plt.ylabel("Frequency")
plt.show()
```

---

# **9. Understanding Coefficients (Feature Importance)**

```python
coef_df = pd.DataFrame({
    "Feature": x.columns,
    "Coefficient": model.coef_
})

coef_df.sort_values(by="Coefficient", ascending=False)
```

Graph:

```python
plt.figure(figsize=(10,6))
plt.barh(coef_df['Feature'], coef_df['Coefficient'])
plt.title("Feature Coefficients")
plt.xlabel("Weight")
plt.ylabel("Feature")
plt.show()
```

---

