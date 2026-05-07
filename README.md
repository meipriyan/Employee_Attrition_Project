# 🏢 HR Analytics: Employee Attrition & Performance Predictor

An end-to-end Machine Learning pipeline and interactive dashboard designed to help HR professionals analyze workforce trends, predict the likelihood of an employee leaving (attrition), and forecast future performance ratings. 

## 🚀 Key Features

* **Exploratory Data Analysis (EDA):** Deep dive into workforce demographics, department-wise attrition, salary trends, and job satisfaction using Pandas and Seaborn.
* **Predictive Modeling:** Dual Random Forest classifiers trained to predict flight risk and performance.
* **Interactive Dashboard:** A user-friendly Streamlit web application allowing users to run real-time AI predictions on employee profiles.
* **Data Preprocessing:** Automated handling of categorical variables using label encoding for seamless machine learning integration.

## 📊 Model Performance

The machine learning models were built using Scikit-Learn's `RandomForestClassifier` and evaluated on a testing split:
* **Attrition Prediction Model:** Achieved **88.10%** accuracy.
* **Performance Rating Model:** Achieved **100.00%** accuracy.

## 🛠️ Tech Stack

* **Programming Language:** Python
* **Data Processing & Analysis:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (Random Forest)
* **Data Visualization:** Matplotlib, Seaborn
* **Web Application:** Streamlit
* **Environment:** Jupyter Notebook

## 📁 Project Structure

* `1_data_analysis.ipynb`: Jupyter notebook containing data cleaning, exploration, and visualization.
* `2_model_training.ipynb`: Jupyter notebook detailing the model training pipeline, feature engineering, and evaluation.
* `app.py`: The main Streamlit web application script for the interactive dashboard.
* `employee_data.csv`: The raw dataset containing employee demographics and work details.
* `cleaned_employee_data.csv`: The processed dataset used by the Streamlit dashboard for predictions.
* `attrition_model.pkl`: Pre-trained Random Forest model for predicting employee attrition.
* `performance_model.pkl`: Pre-trained Random Forest model for predicting employee performance.
* `label_encoders.pkl`: Dictionary of label encoders used to transform categorical text data into numerical values.

## ⚙️ Installation & Setup

To run this project locally on your machine, follow these steps:

1. **Clone the repository**
   ```bash
   git clone [https://github.com/Meipriyan/hr-analytics-predictor.git](https://github.com/Meipriyan/hr-analytics-predictor.git)
   cd hr-analytics-predictor
   Install the required dependencies
2. **Ensure you have Python installed, then run the following command to install the necessary libraries**:
   pip install pandas numpy scikit-learn streamlit matplotlib seaborn joblib
3. **Run the Streamlit Application Launch the web dashboard by running**:
   streamlit run app.py

 💻 Usage
Once the Streamlit app is running (usually accessible at http://localhost:8501), navigate between the two main sections using the sidebar:

📊 Overview Dashboard: View high-level metrics, total employee counts, and key workforce trends.

🤖 Predict Employee Future: Select a specific employee profile from the dataset by their row number to instantly generate AI predictions regarding their risk of leaving and expected performance rating.

👨‍💻 Author
Meipriyan B.Tech in Artificial Intelligence & Data Science  
