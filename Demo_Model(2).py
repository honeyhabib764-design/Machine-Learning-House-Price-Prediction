# Unit 25 | House price prediction | Abubakar Habib
# Install dependencies: python -m pip install pandas numpy matplotlib seaborn scikit-learn==1.8.0
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

folder = Path(__file__).resolve().parent


data = pd.read_csv(folder / "Housing.csv")
print("Dataset shape:", data.shape)
print("Missing entries:", data.isnull().sum().sum())
print(data[["price","area","bedrooms","bathrooms","parking"]].head().to_string(index=False))

# Housing.csv column names, non-null counts and data types from data.info().
data.info()
# Missing-value counts for all 13 columns in Housing.csv.
print(data.isnull().sum())
print("Total missing entries:", data.isnull().sum().sum())

# Separate input features and target
X = data.drop("price", axis=1)
y = data["price"]

# Identify numerical and categorical columns
numerical = X.select_dtypes(include=np.number).columns
categorical = X.select_dtypes(exclude=np.number).columns
print("Numeric:", list(numerical))
print("Categorical:", len(categorical))

# Prepare numerical data
num_process = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Prepare categorical data
cat_process = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", num_process, numerical),
    ("cat", cat_process, categorical)
])
print("Pipeline steps:", list(num_process.named_steps),
      list(cat_process.named_steps))

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

from sklearn.linear_model import LinearRegression

linear_model = Pipeline([
    ("preprocessing", clone(preprocessor)),
    ("model", LinearRegression())
])

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

print("Linear Regression Predictions:")
print(linear_predictions[:5])

from sklearn.neighbors import KNeighborsRegressor

knn_model = Pipeline([
    ("preprocessing", clone(preprocessor)),
    ("model", KNeighborsRegressor(n_neighbors=5))
])

knn_model.fit(X_train, y_train)

knn_predictions = knn_model.predict(X_test)

print("KNN Predictions:")
print(knn_predictions[:5])

from sklearn.svm import SVR

svr_model = Pipeline([
    ("preprocessing", clone(preprocessor)),
    ("model", SVR(kernel="rbf"))
])

svr_model.fit(X_train, y_train)

svr_predictions = svr_model.predict(X_test)

print("SVR Predictions:")
print(svr_predictions[:5])

from sklearn.tree import DecisionTreeRegressor

tree_model = Pipeline([
    ("preprocessing", clone(preprocessor)),
    ("model", DecisionTreeRegressor(
        max_depth=5,
        random_state=42
    ))
])

tree_model.fit(X_train, y_train)

tree_predictions = tree_model.predict(X_test)

print("Decision Tree Predictions:")
print(tree_predictions[:5])

models = {
    "Linear Regression": linear_predictions,
    "KNN Regression": knn_predictions,
    "Support Vector Regression": svr_predictions,
    "Decision Tree Regression": tree_predictions
}


for name, values in models.items():
    print(name, len(values), "predictions")

results = []
for name, predictions in models.items():

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    results.append({
        "Algorithm": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

results_df = pd.DataFrame(results)

results_df.to_csv(folder / "model_scores.csv", index=False)
print(results_df.round(3).to_string(index=False))

import seaborn as sns
plt.figure(figsize=(7, 3))

sns.barplot(
    data=results_df,
    x="Algorithm",
    y="RMSE"
)

plt.title("Comparison of Machine Learning Algorithms")
plt.xlabel("Machine Learning Algorithms")
plt.ylabel("Root Mean Squared Error")
plt.xticks(rotation=15, fontsize=8)

plt.tight_layout()

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Linear Regression": linear_predictions,
    "KNN Regression": knn_predictions,
    "SVR": svr_predictions,
    "Decision Tree": tree_predictions
})

comparison.to_csv(folder / "four_models.csv", index=False)
print(comparison.head(10).round(0).astype(int).to_string(index=False))

# Optional: inspect an individual test property before displaying the charts.
rows = comparison
try:
    choice = input(f"Enter a test home number (1 to {len(rows)}) or press Enter for charts: ").strip()
except EOFError:
    choice = ""
if choice:
    try:
        position = int(choice)
        if not 1 <= position <= len(rows):
            raise ValueError
        print(rows.iloc[position - 1].round(2).to_string())
    except ValueError:
        print("Invalid home number. Showing the charts instead.")
plt.show()
