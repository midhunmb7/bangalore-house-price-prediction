[Try the live house price predictor](https://bangalore-house-price-prediction-kb2bfzvrskgj5uh8uqqb2g.streamlit.app/)

\# Bangalore House Price Prediction



This project compares five regression approaches for estimating house prices in Bangalore. On a test set of 1,897 listings, a Random Forest trained on log-transformed prices achieved the lowest mean absolute error of ₹18.67 lakh.



\[View the project notebook](./ml\_mainprojectfinal.ipynb)



\## Dataset and preparation



The dataset contained 13,320 property listings. After cleaning and filtering, 9,485 listings remained for model development.



\- Filled missing location, size, and society values with the most frequent value in each column. Filled missing bathroom and balcony counts with their respective medians.

\- Converted property area to square feet. For ranges such as `1133 - 1384`, used the midpoint. Converted areas reported in square metres to square feet.

\- Dropped 29 rows with unconvertible area values and removed 692 duplicate rows.

\- Extracted `bedrooms` and `size\_type` from entries such as `2 BHK`. Dropped `society`, `availability`, and the original `size` and `total\_sqft` columns after preparing the model inputs.

\- Trimmed whitespace from location names and grouped locations with three or fewer listings under `other`.

\- Filtered out listings with less than 300 sq ft per bedroom, more than two bathrooms above the bedroom count, or unusually high or low prices per square foot relative to their location.



\## Exploratory analysis



Plotted the distribution of house prices, compared average prices across property-size ranges, and identified the ten most expensive locations in the analysis.



\## Model training



Used an 80/20 split, with 7,588 listings for training and 1,897 for testing. Applied one-hot encoding to `area\_type` and `size\_type`, target encoding to `location`, and standard scaling to the input features. The location encoder was fitted on the training data.



Compared Linear Regression, Decision Tree, and three Random Forest configurations. One forest was tuned with `RandomizedSearchCV` using five-fold cross-validation. Another was trained on log-transformed prices and evaluated in the original price units.



\## Test results



| Model | Mean absolute error (₹ lakh) | R² |

|---|---:|---:|

| Linear Regression | 24.43 | \*\*0.759\*\* |

| Decision Tree | 21.88 | 0.583 |

| Random Forest | 19.45 | 0.733 |

| Tuned Random Forest | 18.98 | 0.753 |

| \*\*Random Forest trained on log price\*\* | \*\*18.67\*\* | 0.739 |



I selected the log-price Random Forest because it had the smallest average absolute error in rupees. Its predictions differed from the recorded prices by ₹18.67 lakh on average, compared with ₹19.45 lakh for the standard Random Forest. Linear Regression achieved the highest R².



The selected model had an RMSE of ₹52.4 lakh and a mean absolute percentage error of about 18%. The gap between MAE and RMSE indicates that some predictions had much larger errors. These results describe the filtered test set.



\## Example prediction



The notebook includes a `predict\_price` function that estimates a property's price in lakh rupees. For example, the model estimated approximately ₹62.6 lakh for a 1,200 sq ft, 2 BHK home in Whitefield.

