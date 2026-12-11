# Egypt House Price Predictor 🏠

A Machine Learning project that estimates residential property prices in
Egypt based on property characteristics such as property type, area,
number of bedrooms and bathrooms, furnishing status, floor level,
payment option, and city.

The project includes the complete workflow, from understanding and
cleaning the dataset to feature engineering, exploratory data analysis,
preprocessing, model training, evaluation, and a Streamlit web
application.

## Project Overview

The goal of this project is to build a regression model that can
estimate the price of a property in Egypt using its details.

Users can enter property information through the Streamlit application
and receive an estimated price in Egyptian Pounds (EGP).

## Features

The application accepts the following inputs:

-   Property type
-   Number of bedrooms
-   Number of bathrooms
-   Property area (sqm)
-   Floor level
-   Furnishing status
-   Payment option
-   City

It then prepares the input features, applies the same feature structure
used during model training, and displays the estimated property price.

## Project Workflow

The project is organized into six main stages:

1.  **Data Understanding** -- Explore the dataset structure, data types,
    missing values, duplicates, descriptive statistics, and unique
    values.
2.  **Data Cleaning** -- Correct data types, standardize categorical
    values, handle invalid entries, detect outliers, remove duplicates,
    and handle missing values.
3.  **Feature Engineering** -- Create additional features to represent
    property characteristics:
    -   `Area_Per_Bedroom`
    -   `Bathrooms_Per_Bedroom`
    -   `Total_Rooms`
    -   `price_per_m2` (used during analysis, then removed before
        training to avoid target leakage)
    -   `Rooms_Per_100sqm`
    -   `Property_Size_Class`
4.  **Exploratory Data Analysis (EDA)** -- Explore relationships between
    property prices and property features using visualizations.
5.  **Data Preprocessing** -- Encode categorical features, apply a
    logarithmic transformation to the target (`Log_Price`), encode city
    values using one-hot encoding, and split the data into training,
    validation, and test sets.
6.  **Model Training & Evaluation** -- Train and compare regression
    models using MAE, RMSE, and R² Score.

## Models

The following regression models were evaluated:

-   Linear Regression
-   Random Forest Regressor
-   XGBoost Regressor

### Validation Results

The following results were obtained on the validation set after
converting predictions back to EGP.

  Model                     MAE (EGP)      RMSE (EGP)     R² Score
  ------------------- --------------- --------------- ------------
  **XGBoost**           **1,157,583**   **1,940,431**   **0.8019**
  Random Forest             1,171,358       1,991,311       0.7914
  Linear Regression         1,395,525       2,286,575       0.7250

**XGBoost** achieved the best validation performance among the evaluated
models and was saved for use in the application.

> These are validation results from the project notebook, not final
> test-set results.

## Project Structure

``` text
Egypt house prices Predictor/
│
├── App/
│   └── app.py
│
├── Data/
│   ├── raw/
│   │   └── Egypt_Houses_Price.csv
│   │
│   └── processed/
│       ├── eg_house_cleaned.csv
│       ├── eg_house_feature.csv
│       │
│       └── Train_Test_Split/
│           ├── X_train.csv
│           ├── X_val.csv
│           ├── X_test.csv
│           ├── y_train.csv
│           ├── y_val.csv
│           └── y_test.csv
│
├── Model/
│   └── XGBoost.pkl
│
└── Notebook/
    ├── 01- Data Understanding.ipynb
    ├── 02- Data Cleaning.ipynb
    ├── 03- Feature Enginnering.ipynb
    ├── 04- Exploratory Data Analysis (EDA).ipynb
    ├── 05- Data Preprocessing.ipynb
    └── 06- Model Training & Evaluation.ipynb
```

## Installation

Clone the repository:

``` bash
git clone <YOUR_REPOSITORY_URL>
cd "Egypt house prices Predictor"
```

Install the required libraries:

``` bash
pip install streamlit pandas numpy scikit-learn xgboost joblib matplotlib seaborn jupyter
```

## Run the Application

From the project root directory, run:

``` bash
streamlit run App/app.py
```

The application will open in your browser. Enter the property details
and click **Predict Price** to get the estimated price in EGP.

## Technologies Used

-   **Python** -- Main programming language
-   **Pandas & NumPy** -- Data manipulation and numerical operations
-   **Matplotlib & Seaborn** -- Data visualization
-   **Scikit-learn** -- Data splitting and model evaluation
-   **XGBoost** -- Final regression model
-   **Joblib** -- Model persistence
-   **Streamlit** -- Interactive web application
-   **Jupyter Notebook** -- Project experimentation and documentation

## Notes

-   The target variable is transformed using the natural logarithm:
    `Log_Price = np.log(Price)`.
-   Predictions are converted back to the original price scale using
    `np.exp()`.
-   The application uses the saved training feature columns to maintain
    the expected model input structure.
-   The saved model, processed datasets, and training feature files are
    expected to remain in their specified project folders.

## Future Improvements

-   Evaluate the final model on the held-out test set.
-   Improve prediction accuracy through further feature engineering and
    hyperparameter tuning.
-   Add price comparisons with similar properties.
-   Improve the user interface and provide more insights about predicted
    prices.

------------------------------------------------------------------------

**Egypt House Price Predictor** --- Machine Learning project for
estimating residential property prices in Egypt.
