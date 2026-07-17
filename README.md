# House Price Prediction via Random Forest Regression
**Author:** Subhasis Roy, Data Scientist

## Problem Statement
The objective of this project is to build a predictive machine learning model to estimate the sale prices of houses based on various property features.

## Dataset Details
* **Source:** Kaggle (House Prices - Advanced Regression Techniques)
* **Description:** The dataset contains detailed features of residential homes. Key variables such as Lot Area, Overall Quality, Year Built, and Living Area were selected to predict the final Sale Price.

## Approach
* **Data Preprocessing:** Handled missing values and selected key numerical features for the regression analysis.
* **Model Selection:** Utilized a Random Forest Regressor due to its robustness and ability to handle non-linear relationships in real estate data.
* **Training & Testing:** Split the dataset into an 80% training set and a 20% testing set to ensure the model could generalize to unseen data.
* **Evaluation:** Evaluated the model's accuracy using Root Mean Squared Error (RMSE) and analyzed feature importance to understand which property attributes drive valuation.

## Results
* **Model Performance:** The Random Forest model successfully predicted house prices, providing a reliable baseline for real estate valuation.
* **Key Drivers of Value:** Extracted the feature importances from the model, revealing which property characteristics (e.g., Overall Quality, Living Area) had the most significant impact on the final sale price.
  *(See Feature Importance chart below)*
  ![Feature Importance](Feature_Importance.png)
  
