
Energy (Appliances) Consumption Prediction
Project Overview
This project uses supervised machine learning regression algorithms to predict household appliance energy consumption.

The project uses the Appliances Energy Prediction dataset. The target variable is Appliances, which represents energy consumption in watt-hours (Wh).

Dataset
Dataset name: Appliances Energy Prediction
Source: UCI Machine Learning Repository
Original records: 19,735
Original columns: 29
Target variable: Appliances
Task: Regression
Dataset source: https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction

Place energydata_complete.csv inside the project's dataset folder before running the preprocessing script.

Project Workflow
The project follows these main steps:

Exploratory Data Analysis (EDA): Explore the dataset and examine its features and distributions.
Data Preprocessing: Prepare the dataset, perform the required feature engineering, split the data into training and testing sets, and apply scaling.
Model Training: Train the selected regression algorithms using the prepared training data.
Model Evaluation: Evaluate model performance on the test data using MAE, MSE, RMSE, and R² Score.
Model Comparison: Compare the models and identify the best-performing model.
The EDA and preprocessing stage is implemented in src/eda_preprocessing.py. Its prepared outputs are:

dataset/train_prepared.csv
dataset/test_prepared.csv
The model training script uses these prepared files directly. It does not repeat or modify the preprocessing stage.

Regression Models
The final comparison contains three models:

1. Simple Linear Regression
Uses one input feature. The script automatically selects the feature with the strongest absolute correlation with the target, based on the training data.

2. Multiple Linear Regression
Uses all available input features to predict appliance energy consumption.

3. Extra Trees Regressor
An ensemble learning model that combines multiple randomized decision trees. The final model configuration uses 500 trees.

Model Evaluation
The models are evaluated using the following metrics:

MAE (Mean Absolute Error): Measures the average absolute difference between actual and predicted values. Lower is better.
MSE (Mean Squared Error): Measures the average squared prediction error. Lower is better.
RMSE (Root Mean Squared Error): The square root of MSE, expressed in the target's unit (Wh). Lower is better.
R² Score: Measures how much of the variation in the target is explained by the model. Higher is better.
Final Results
Model	MAE	MSE	RMSE	R² Score
Extra Trees Regressor	13.0039	396.4088	19.9100	0.7843
Multiple Linear Regression	26.4867	1269.7938	35.6342	0.3091
Simple Linear Regression	29.5158	1594.6261	39.9328	0.1324
Best Model
Extra Trees Regressor achieved the best performance:

MAE: 13.0039 Wh
MSE: 396.4088
RMSE: 19.9100 Wh
R² Score: 0.7843 (78.43%)
Based on these test-set results, Extra Trees Regressor is the best-performing model among the three models evaluated.

Project Outputs
The model training script saves the following files in the results folder:

model_comparison.csv — evaluation metrics for all three models.
best_model.pkl — the best-performing trained model.
actual_vs_predicted.png — scatter plot comparing actual and predicted values for the selected best model.
residual_analysis.png — residual plot for the selected best model.
How to Run
Run the commands from the project root directory in PowerShell.

1. Install dependencies
py -3.10 -m pip install pandas numpy matplotlib scikit-learn joblib
2. Run EDA and preprocessing
py -3.10 .\src\eda_preprocessing.py .\dataset\energydata_complete.csv
If the preprocessing script is already completed and the prepared CSV files exist, you can skip this step.

3. Train and evaluate the models
py -3.10 .\src\model_training.py
After execution, check the results folder for the comparison table, saved model, and visualizations.

Conclusion
The experiment shows that the Extra Trees Regressor performs better than both Simple Linear Regression and Multiple Linear Regression on the prepared test dataset. It achieved an R² Score of 0.7843, making it the best model in the final comparison.