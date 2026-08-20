\#  Student Performance Predictor



A machine learning project that predicts students' average academic performance based on demographic and educational factors.



\##  Project Objective



The objective of this project is to analyze student performance and build a machine learning model to predict a student's average score.



\##  Dataset



The project uses the Students Performance dataset containing information about:



\- Gender

\- Race/Ethnicity

\- Parental Level of Education

\- Lunch

\- Test Preparation Course

\- Math Score

\- Reading Score

\- Writing Score



An Average\_score feature was created from the math, reading, and writing scores.



\##  Exploratory Data Analysis



The project includes analysis of:



\- Gender vs Average Score

\- Parental Education vs Average Score

\- Lunch vs Average Score

\- Distribution of Average Scores

\- Correlation between subjects



\##  Machine Learning Models



Three regression models were evaluated:



1\. Linear Regression

2\. Decision Tree Regressor

3\. Random Forest Regressor



\### Model Performance



| Model | MAE | MSE | RMSE |

|---|---:|---:|---:|

| Linear Regression | 10.49 | 179.60 | 13.40 |

| Decision Tree | 11.20 | 195.30 | 13.97 |

| Random Forest | 9.35 | 155.40 | 12.46 |



> Note: The final deployment currently uses Linear Regression based on the original project selection.



\##  Deployment



The project includes a Streamlit application that allows users to enter student information and receive a predicted average score.



\##  Technologies Used



\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- Joblib

\- Streamlit

\- Git \& GitHub



\## Run Locally




