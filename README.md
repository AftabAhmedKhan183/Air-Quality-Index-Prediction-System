🌫️ Air Quality Index (AQI) Prediction System

A machine learning-powered web application that predicts the Air Quality Index (AQI) using environmental, pollutant, sensor, and time-based features. The application provides interactive predictions, model comparisons, data visualizations, and batch prediction through a user-friendly Streamlit dashboard.

---

📌 Overview

Air pollution is a major environmental and public health concern. This project uses machine learning algorithms to estimate air quality from environmental parameters and pollutant measurements.

Since the original dataset does not contain a direct AQI column, the target AQI is derived from CO and NO₂ measurements using the US EPA breakpoint-based approach. Machine learning models are then trained to predict this derived AQI using other available features.

✨ Features

- Interactive AQI Prediction – Predict AQI using adjustable environmental and sensor parameters.
- Multiple ML Models – Compare predictions from Random Forest, Artificial Neural Network (MLP), and Linear Regression.
- AQI Classification – Categorize predictions into Good, Moderate, Unhealthy for Sensitive Groups, Unhealthy, Very Unhealthy, and Hazardous.
- Visual AQI Gauge – Interactive gauge displaying the predicted AQI.
- Model Comparison – Evaluate models using R², Cross-Validation R², MAE, and RMSE.
- Scenario Presets – Explore predefined scenarios such as:
  - Typical Day
  - Winter Rush Hour
  - Summer Afternoon
  - Quiet Night
- Data Insights – Explore correlation matrices, AQI distributions, hourly trends, monthly trends, and feature importance.
- Batch Prediction – Upload CSV files to generate predictions for multiple records simultaneously.
- CSV Export – Download prediction results for further analysis.

🛠️ Tech Stack

Technology| Purpose
Python| Programming language
Pandas| Data manipulation and preprocessing
Scikit-learn| Machine learning models and evaluation
Streamlit| Interactive web application
Plotly| Interactive charts and visualizations
Pickle| Model serialization and loading

🤖 Machine Learning Models

The project implements and compares three machine learning algorithms:

1. Random Forest Regressor

An ensemble learning algorithm that combines multiple decision trees to improve prediction accuracy and reduce overfitting.

2. Artificial Neural Network (ANN – MLP)

A Multi-Layer Perceptron neural network that learns nonlinear relationships between environmental variables and AQI.

3. Linear Regression

A regression algorithm that models the relationship between input features and the target AQI using a linear equation.

Evaluation Metrics

The models are evaluated using:

- R² Score: Measures how much variance in the target is explained by the model.
- Cross-Validation R²: Evaluates model generalization across multiple validation folds.
- MAE (Mean Absolute Error): Measures average absolute prediction error.
- RMSE (Root Mean Squared Error): Penalizes larger prediction errors more strongly.

📊 Dataset

Dataset: UCI Air Quality Dataset

The dataset contains hourly measurements collected using a multisensor device in an Italian city between March 2004 and April 2005.

Features Used

Gas Sensor Measurements

- PT08.S1 (CO)
- PT08.S2 (NMHC)
- PT08.S3 (NOx)
- PT08.S4 (NO₂)
- PT08.S5 (O₃)

Pollutant Measurements

- C6H6 (Benzene)
- NOx

Weather Parameters

- Temperature
- Relative Humidity
- Absolute Humidity

Time-Based Features

- Hour
- Month

Data Preprocessing

- Replaced invalid "-200" sensor readings with missing values.
- Removed NMHC(GT) due to a high percentage of missing values.
- Removed rows with missing target or required sensor readings.
- Derived AQI from CO and NO₂ using US EPA breakpoints.
- Excluded direct target-generating CO and NO₂ measurements from model input to avoid direct target leakage.
- Applied feature scaling to Linear Regression and ANN pipelines.

🖥️ Application Modules

The Streamlit dashboard contains five major sections:

🎯 Predict

- Adjust environmental parameters using sliders.
- Select a machine learning model.
- View the predicted AQI using an interactive gauge.
- See the AQI category and recommended precautions.
- Compare predictions from all available models.

📊 Compare Models

- View model evaluation metrics.
- Compare Test R² and Cross-Validation R².
- Analyze Actual vs Predicted values.
- Examine Random Forest feature importance.

🔍 Data Insights

- Correlation matrix.
- Hourly AQI trends.
- Monthly AQI trends.
- AQI distribution.

📁 Batch Predict

- Upload a CSV file containing input features.
- Generate predictions using all available models.
- View predictions and AQI categories.
- Download the resulting CSV file.

ℹ️ About

Provides information about the dataset, target generation, preprocessing, model methodology, and limitations.

📂 Project Structure

Air-Quality-Index-Prediction-System/
│
├── app.py
├── requirements.txt
│
├── model_files/
│   ├── random_forest.pkl
│   ├── ann.pkl
│   ├── linear_regression.pkl
│   └── meta.pkl
│
└── README.md

«Note: The application expects trained model files inside the "model_files/" directory. Ensure all required model artifacts are available in this location before running the application.»

⚙️ Installation & Setup

1. Clone the Repository

git clone https://github.com/AftabAhmedKhan183/Air-Quality-Index-Prediction-System.git

2. Navigate to the Project Directory

cd Air-Quality-Index-Prediction-System

3. Create a Virtual Environment (Recommended)

python -m venv venv

Activate it:

Windows

venv\Scripts\activate

Linux/macOS

source venv/bin/activate

4. Install Dependencies

pip install -r requirements.txt

5. Run the Application

streamlit run app.py

The application will open in your browser, usually at:

http://localhost:8501

📦 Dependencies

streamlit
pandas
plotly
scikit-learn

📈 AQI Categories

AQI Range| Category| Health Recommendation
0–50| Good| Air quality is satisfactory
51–100| Moderate| Sensitive individuals should limit prolonged outdoor exertion
101–150| Unhealthy for Sensitive Groups| Sensitive groups should reduce outdoor exertion
151–200| Unhealthy| Limit prolonged outdoor activity
201–300| Very Unhealthy| Avoid outdoor exertion
301–500| Hazardous| Stay indoors and follow health advisories

⚠️ Limitations

- Predictions depend on the quality and distribution of the training dataset.
- The dataset represents measurements collected in a specific location and time period.
- Sensor drift may affect predictions on future or unseen data.
- Random train-test splits may produce better evaluation scores than time-based splits.
- The model should not be considered a replacement for official air quality monitoring systems.

🚀 Future Improvements

- Integrate real-time air quality data from APIs.
- Add location-based AQI prediction.
- Implement time-series forecasting for future AQI.
- Deploy the application to Streamlit Community Cloud.
- Improve model generalization using time-based validation.
- Add additional pollutants and environmental parameters.
- Implement automated model retraining.

👨‍💻 Author

Aftab Ahmed Khan

Computer Science & Engineering Student | Machine Learning & Software Development Enthusiast

GitHub: "@AftabAhmedKhan183" (https://github.com/AftabAhmedKhan183)

Project Repository: "Air Quality Index Prediction System" (https://github.com/AftabAhmedKhan183/Air-Quality-Index-Prediction-System)

---

⭐ If you find this project interesting, consider giving it a star!
