import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = pd.read_csv("C:\\Users\\HP\\Desktop\\codexintern\\task2\\train.csv")
print(data.head())

features = ["OverallQual", "GrLivArea", "GarageCars", "TotalBsmtSF", "FullBath", "YearBuilt"]
X = data[features]
y = data["SalePrice"]

X = X.fillna(0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Predict for a new house
new_house = pd.DataFrame({
    "OverallQual": [7],
    "GrLivArea": [2000],
    "GarageCars": [2],
    "TotalBsmtSF": [800],
    "FullBath": [2],
    "YearBuilt": [2010]
})

predicted_price = model.predict(new_house)
print("Predicted Price: $", predicted_price[0])

importance = model.coef_
for i, col in enumerate(features):
    print(f"{col}: {importance[i]}")

#insights from the model
# House quality & size matter most (OverallQual, Living Area).
# Garage capacity significantly boosts price.
# Bathrooms effect is misleading due to overlap with other variables (needs feature engineering).
# Model does well but could improve by handling more features (location, neighborhood, renovations).