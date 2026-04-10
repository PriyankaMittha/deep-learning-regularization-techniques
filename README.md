# 🧠 Regularization Techniques in Machine Learning & Deep Learning

This project demonstrates the implementation of **Regularization techniques** using both:

* 📊 Machine Learning models (Ridge, Lasso, ElasticNet)
* 🤖 Deep Learning model (Neural Network with Dropout)

The goal is to **reduce overfitting** and improve **model generalization**.

---

## 📌 📖 What is Regularization?

Regularization is a technique used to **prevent overfitting** by adding a penalty to the model’s complexity.

👉 In simple words:
**Regularization helps the model learn patterns instead of memorizing training data.**

---

## 🎯 Why Regularization?

Without regularization:

* High training accuracy ✅
* Poor test performance ❌ (Overfitting)

With regularization:

* Better generalization ✅
* Stable performance on unseen data 🚀

---

## 🧪 Dataset Used

* **California Housing Dataset**
* Predicts housing prices based on:

  * Median income
  * House age
  * Population
  * Location

---

## ⚙️ Data Preprocessing

* Train-Test Split (80-20)
* Feature Scaling using StandardScaler

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

---

# 🧩 Regularization Techniques Implemented

---

## 1️⃣ Ridge Regression (L2 Regularization)

### 📌 Definition

Adds **squared weights penalty** to the loss function.

### 📐 Formula

```
Loss = Original Loss + λ * Σw²
```

### 🎯 Key Points

* Reduces large weights
* Does NOT make weights zero
* Keeps all features

### 💻 Implementation

```python
from sklearn.linear_model import Ridge

ridge = Ridge(alpha=0.1)
ridge.fit(X_train_scaled, y_train)
```

---

## 2️⃣ Lasso Regression (L1 Regularization)

### 📌 Definition

Adds **absolute weights penalty** to the loss function.

### 📐 Formula

```
Loss = Original Loss + λ * Σ|w|
```

### 🎯 Key Points

* Can make some weights = 0
* Performs feature selection
* Creates sparse model

### 💻 Implementation

```python
from sklearn.linear_model import Lasso

lasso = Lasso(alpha=0.1)
lasso.fit(X_train_scaled, y_train)
```

---

## 3️⃣ ElasticNet Regression (L1 + L2)

### 📌 Definition

Combination of **L1 and L2 regularization**

### 📐 Formula

```
Loss = Original Loss + λ1 * Σ|w| + λ2 * Σw²
```

### 🎯 Key Points

* Combines Ridge & Lasso
* Works well when features are correlated

### 💻 Implementation

```python
from sklearn.linear_model import ElasticNet

elastic_net = ElasticNet(alpha=0.1, l1_ratio=0.5)
elastic_net.fit(X_train_scaled, y_train)
```

---

## 4️⃣ Dropout (Deep Learning Regularization)

### 📌 Definition

Randomly drops neurons during training to prevent overfitting.

### 🎯 Key Points

* Prevents neuron dependency
* Improves generalization
* Widely used in neural networks

### 💻 Implementation

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(1)
])
```

👉 20% neurons are randomly ignored during training

---

## 🏗️ Deep Learning Model Architecture

* Input Layer
* Dense Layer (ReLU)
* Dropout Layer (0.2)
* Dense Layer (ReLU)
* Output Layer (Regression)

---

## 📊 Evaluation Metric

* **Mean Squared Error (MSE)**

```python
from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_test, predictions)
```

---

## 📈 Results

| Model                    | Output             |
| ------------------------ | ------------------ |
| Ridge                    | Printed in console |
| Lasso                    | Printed in console |
| ElasticNet               | Printed in console |
| Neural Network (Dropout) | Printed in console |

---

## 🧠 Key Learnings

* Regularization reduces overfitting effectively
* L1 helps in feature selection
* L2 stabilizes the model
* ElasticNet combines advantages of both
* Dropout improves neural network generalization

---

## 🛠️ Technologies Used

* Python 🐍
* Scikit-learn
* TensorFlow / Keras
* NumPy

---

## 📂 Project Structure

```
deep-learning-regularization-techniques/
│── regularization_in_DL.ipynb
│── README.md
│── requirements.txt
```

---

## ▶️ How to Run

1. Clone the repository

```
git clone https://github.com/PriyankaMittha/deep-learning-regularization-techniques.git
```

2. Install dependencies

```
pip install -r requirements.txt
```

3. Run Jupyter Notebook

```
jupyter notebook
```

---

## 🚀 Future Improvements

* Add training vs validation loss graphs
* Compare models visually
* Hyperparameter tuning
* Add cross-validation

---

## 🙌 Author

**Priyanka Mittha**

* 📧 Email: [mitthapriyanka16@gmail.com](mailto:mitthapriyanka16@gmail.com)
* 🔗 LinkedIn: https://www.linkedin.com/in/priyanka-mittha
* 💻 GitHub: https://github.com/PriyankaMittha

