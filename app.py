import streamlit as st
import pandas as pd
import pickle
import os

# -----------------------
# Load Trained Models
# -----------------------
model_names = [
    "LinearRegression", "RobustRegression", "RidgeRegression", "LassoRegression", "ElasticNet",
    "PolynomialRegression", "SGDRegressor", "ANN", "RandomForest", "SVM", "LGBM",
    "XGBoost", "KNN"
]

models = {}
for name in model_names:
    file_path = f"{name}_model.pkl"   # from model.py
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            models[name] = pickle.load(f)

# Load evaluation results
try:
    results_df = pd.read_csv("model_performance.csv")  # from model.py
except FileNotFoundError:
    results_df = pd.DataFrame()

# -----------------------
# Streamlit UI
# -----------------------
st.set_page_config(page_title="House Price Prediction", layout="wide")

st.title("🏡 House Price Prediction App")
st.markdown("Built with **Machine Learning** models for predicting house prices.")

# Sidebar - Select Model
st.sidebar.header("⚙️ Model Selection")
model_name = st.sidebar.selectbox("Choose a Model", list(models.keys()))

# Sidebar - Input Features
st.sidebar.header("📥 Input Features")
income = st.sidebar.number_input("Avg. Area Income", min_value=0.0, step=1000.0)
house_age = st.sidebar.number_input("Avg. Area House Age", min_value=0.0, step=1.0)
rooms = st.sidebar.number_input("Avg. Area Number of Rooms", min_value=0.0, step=1.0)
bedrooms = st.sidebar.number_input("Avg. Area Number of Bedrooms", min_value=0.0, step=1.0)
population = st.sidebar.number_input("Area Population", min_value=0.0, step=100.0)

# Prediction Button
if st.sidebar.button("🔮 Predict Price"):
    if model_name in models:
        input_df = pd.DataFrame([{
            "Avg. Area Income": income,
            "Avg. Area House Age": house_age,
            "Avg. Area Number of Rooms": rooms,
            "Avg. Area Number of Bedrooms": bedrooms,
            "Area Population": population
        }])
        prediction = models[model_name].predict(input_df)[0]
        st.success(f"💰 Predicted House Price ({model_name}): **${prediction:,.2f}**")
    else:
        st.error("❌ Selected model not found.")

# -----------------------
# Show Model Performance
# -----------------------
st.markdown("---")
st.subheader("📊 Model Performance Comparison")

if not results_df.empty:
    st.dataframe(results_df.style.highlight_max(axis=0, color="lightgreen"))
    st.bar_chart(results_df.set_index("Model")[["R2"]])  # Visual comparison
else:
    st.warning("No model performance file found. Run `model.py` first.")

# Footer
st.markdown("---")
st.caption("🚀 Developed by Mirza Naveed Baig | Data Science Project")


# from flask import Flask, render_template, request, jsonify
# import pandas as pd
# import pickle
# import os

# app = Flask(__name__)

# # List of models to load
# model_names = [
#     'LinearRegression', 'RobustRegression', 'RidgeRegression', 'LassoRegression', 'ElasticNet',
#     'PolynomialRegression', 'SGDRegressor', 'ANN', 'RandomForest', 'SVM', 'LGBM',
#     'XGBoost', 'KNN'
# ]

# # Load models safely
# models = {}
# for name in model_names:
#     file_path = f"{name}.pkl"
#     if os.path.exists(file_path):
#         with open(file_path, "rb") as f:
#             models[name] = pickle.load(f)

# # Load evaluation results (make sure CSV exists)
# try:
#     results_df = pd.read_csv("model_evaluation_results.csv")
# except FileNotFoundError:
#     results_df = pd.DataFrame()  # fallback empty dataframe

# @app.route("/")
# def index():
#     return render_template("index.html", model_names=models.keys())

# @app.route("/predict", methods=["POST"])
# def predict():
#     model_name = request.form.get("model")
#     try:
#         input_data = {
#             "Avg. Area Income": float(request.form["Avg. Area Income"]),
#             "Avg. Area House Age": float(request.form["Avg. Area House Age"]),
#             "Avg. Area Number of Rooms": float(request.form["Avg. Area Number of Rooms"]),
#             "Avg. Area Number of Bedrooms": float(request.form["Avg. Area Number of Bedrooms"]),
#             "Area Population": float(request.form["Area Population"])
#         }
#         input_df = pd.DataFrame([input_data])
#     except Exception as e:
#         return jsonify({"error": f"Invalid input: {e}"}), 400

#     if model_name in models:
#         model = models[model_name]
#         try:
#             prediction = model.predict(input_df)[0]
#             return render_template("results.html", prediction=prediction, model_name=model_name)
#         except Exception as e:
#             return jsonify({"error": f"Prediction error: {e}"}), 500
#     else:
#         return jsonify({"error": "Model not found"}), 400

# @app.route("/results")
# def results():
#     if results_df.empty:
#         return "No evaluation results available."
#     return render_template("model.html", tables=[results_df.to_html(classes="data")], titles=results_df.columns.values)

# if __name__ == "__main__":
#     app.run(debug=True)
# #

# app.py