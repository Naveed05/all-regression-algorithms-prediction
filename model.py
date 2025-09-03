import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import (LinearRegression, Ridge, Lasso, ElasticNet, SGDRegressor, HuberRegressor)
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
import lightgbm as lgb
import xgboost as xgb
import pickle

# Load dataset
df = pd.read_csv(r'C:\Users\mirza\Desktop\datasets\usa.csv')

# Features and target
X = df.drop(['Price', 'Address'], axis=1)
y = df['Price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Define models
models = {
    'LinearRegression': LinearRegression(),
    'RobustRegression': HuberRegressor(),
    'RidgeRegression': Ridge(),
    'LassoRegression': Lasso(),
    'ElasticNet': ElasticNet(),
    'PolynomialRegression': Pipeline([
        ('poly', PolynomialFeatures(degree=4)),
        ('linear', LinearRegression())
    ]),
    'SGDRegressor': Pipeline([
        ('scaler', StandardScaler()),
        ('sgd', SGDRegressor(max_iter=1000, tol=1e-3))
    ]),
    'ANN': Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPRegressor(hidden_layer_sizes=(100,), max_iter=1000))
    ]),
    'RandomForest': RandomForestRegressor(),
    'SVM': Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVR())
    ]),
    'LGBM': lgb.LGBMRegressor(),
    'XGBoost': xgb.XGBRegressor(),
    'KNN': Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsRegressor())
    ])
}

results = []

# Train & Evaluate models
for name, model in models.items():
    print(f"🔄 Training {name}...")
    try:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results.append({
            'Model': name,
            'MAE': mae,
            'MSE': mse,
            'R2': r2
        })

        # Save trained model
        with open(f'{name}.pkl', 'wb') as f:
            pickle.dump(model, f)

        print(f"✅ {name} trained & saved successfully!")

    except Exception as e:
        print(f"❌ {name} failed: {e}")

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv('model_evaluation_results.csv', index=False)

print("\n🎉 All models processed!")
print("📁 Models saved as .pkl")
print("📊 Evaluation results saved to model_evaluation_results.csv")

# To run this script: python model.py
