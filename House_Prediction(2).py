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


cat_process = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

ames = pd.read_csv(folder / "train.csv")
print("Rows and columns:", ames.shape)
print(ames[["LotFrontage","GarageYrBlt","SalePrice"]].isna().sum())
print(ames[["Id","OverallQual","GrLivArea","YearBuilt","SalePrice"]].head().to_string(index=False))

features=ames.drop(columns=['Id','SalePrice'])
target=ames.SalePrice
tr,ts,yt,ys=train_test_split(features,target,test_size=.2,random_state=42)
nums=features.select_dtypes(include='number').columns
cats=features.select_dtypes(exclude='number').columns
print("Training:", tr.shape, " Testing:", ts.shape)
print(len(nums), "numeric and", len(cats), "categorical features")

# Removing the identifier and target leaves 79 input features for the Ames model.
features = ames.drop(columns=['Id', 'SalePrice'])
target = ames['SalePrice']
print('Original dimensions:', ames.shape)
print('Input dimensions:', features.shape)
print('Target:', target.name)
print('Id in inputs:', 'Id' in features)
print('SalePrice in inputs:', 'SalePrice' in features)
print(features.columns[:8].tolist())

from sklearn.ensemble import RandomForestRegressor
prep=ColumnTransformer([
    ('num',SimpleImputer(strategy='median'),nums),
    ('cat',clone(cat_process),cats)])
forest=RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=2)
app=Pipeline([('prep',prep),('forest',forest)])
app.fit(tr,yt)
pred=app.predict(ts)
print('Ames:',ames.shape,tr.shape,ts.shape,len(nums),len(cats))
print('First test estimate (USD):',pred[0])

# The fitted Ames imputers fill numeric and categorical gaps in the test data.
num_fill = prep.named_transformers_['num']
cat_fill = prep.named_transformers_['cat'].named_steps['imputer']
print(num_fill, cat_fill, sep='\n')
print('Missing numeric values before:', ts[nums].isna().sum().sum())
print('Missing numeric values after:', pd.isna(num_fill.transform(ts[nums])).sum())
print('Missing categories before:', ts[cats].isna().sum().sum())
print('Missing categories after:', pd.isna(cat_fill.transform(ts[cats])).sum())

# How one-hot encoding represents the neighbourhood of the first test property.
columns = prep.get_feature_names_out()
names = [s for s in columns if 'Neighborhood_' in s]
print('Neighbourhood columns:', len(names))
print(names[:3])
first = prep.transform(ts.iloc[:1])
print('Encoded shape:', first.shape)
print('Original value:', ts.Neighborhood.iloc[0])
print([s for s in names if first[0,list(columns).index(s)] == 1])

# The training and test sets contain no shared property IDs.
train_ids = set(ames.loc[tr.index, 'Id'])
test_ids = set(ames.loc[ts.index, 'Id'])
print('Training homes:', len(train_ids))
print('Test homes:', len(test_ids))
print('Shared IDs:', len(train_ids & test_ids))
print('Total unique homes:', len(train_ids | test_ids))
print('Encoded training matrix:', prep.transform(tr).shape)
print('Encoded test matrix:', prep.transform(ts).shape)

# The fitted forest estimates the price of one unseen home and compares it with the sale price.
home = ts.iloc[[0]]
print(home[['Neighborhood', 'OverallQual', 'GrLivArea', 'YearBuilt']])
estimate = app.predict(home)[0]
print('Property ID:', ames.loc[home.index[0], 'Id'])
print(f'Estimated price: ${estimate:,.2f}')
print(f'Actual price:    ${ys.iloc[0]:,.2f}')
print(f'Absolute error:  ${abs(ys.iloc[0] - estimate):,.2f}')

out=pd.DataFrame({'Id':ames.loc[ts.index,'Id'],'Actual':ys,'Estimated':pred,
                  'Error':ys-pred,'Absolute error':abs(ys-pred)})
out.to_csv(folder / 'house_price_predictions.csv',index=False,float_format='%.2f')
print("Saved", len(out), "predictions")
print(out.head().round(2).to_string(index=False))

# Reopening the saved predictions file confirms that all 292 estimates match the model output to the cent.
saved = pd.read_csv(folder / 'house_price_predictions.csv')
print(saved.head(10).to_string(index=False))
print('Rows saved:', len(saved))
print('Distinct IDs:', saved.Id.nunique())
print('Estimates match:', np.allclose(saved.Estimated, pred, atol=.0051, rtol=0))

# Six examples selected by features only
cases=[]
for label,mask in [('Standard',(ts.OverallQual==5)&ts.GrLivArea.between(1200,1600)),
                    ('Large',ts.GrLivArea>2500),('High quality',ts.OverallQual>=9),
                    ('Older',ts.YearBuilt<1920),('Other area',ts.Neighborhood!='NAmes'),
                    ('Missing frontage',ts.LotFrontage.isna())]:
    if label=='Other area':
        mask=ts.Neighborhood!=ts.loc[cases[0],'Neighborhood']
    i=next(j for j in ts.index[mask] if j not in cases)
    cases.append(i)
checks=out.loc[cases].copy()
checks['Area']=ts.GrLivArea
checks['Quality']=ts.OverallQual
checks['Built']=ts.YearBuilt
checks['District']=ts.Neighborhood
checks['Frontage']=ts.LotFrontage

checks.to_csv(folder / 'six_cases.csv',index=False)
# The six properties from Table 10, including the home with missing street frontage.
print(checks[['Id','Area','Quality','Built','District','Frontage']].to_string(index=False))
print(checks[['Id','Actual','Estimated','Absolute error']].round(2).to_string(index=False))
print('Valid predictions:', checks.Estimated.notna().sum())

scores = []
samples = [("Training", yt, app.predict(tr)), ("Test", ys, pred),
           ("Median baseline", ys, np.repeat(yt.median(), len(ys)))]
for label, y, p in samples:
    mse = mean_squared_error(y, p)
    scores.append([label, len(y), mean_absolute_error(y,p),
                   mse, np.sqrt(mse), r2_score(y,p)])
scores = pd.DataFrame(scores, columns=[
    "Sample","Rows","MAE","MSE","RMSE","R2"])
scores.to_csv(folder / "ames_scores.csv", index=False)
print(scores.round(3).to_string(index=False))

# Training and test results for the original 100-tree forest, including the difference in R².
training = app.predict(tr)
train_r2 = r2_score(yt, training)
test_r2 = r2_score(ys, pred)
print('Training R-squared:', round(train_r2, 4))
print('Test R-squared:', round(test_r2, 4))
print('Difference:', round(train_r2 - test_r2, 4))
print('Training MAE:', round(mean_absolute_error(yt, training), 2))
print('Test MAE:', round(mean_absolute_error(ys, pred), 2))

# Separate Stage 4 test with 300 trees on the same Ames split. The original results in Table 13 use 100 trees.
from sklearn.base import clone
model300 = clone(app).set_params(forest__n_estimators=300)
_ = model300.fit(tr, yt)
p300 = model300.predict(ts)
print('Trees in original model:', len(forest.estimators_))
print('Trees in Stage 4 test:', len(model300.named_steps['forest'].estimators_))
print('Test homes:', len(p300))
print('MAE:', round(mean_absolute_error(ys, p300), 2))
print('RMSE:', round(np.sqrt(mean_squared_error(ys, p300)), 2))
print('R-squared:', round(r2_score(ys, p300), 4))

fig, ax = plt.subplots(1, 2, figsize=(7, 3))
ax[0].scatter(ys/1000, pred/1000, s=12, alpha=.6)
ax[0].plot([0,800], [0,800], "--", color="orange")
ax[0].set(xlabel="Sale price ($000)", ylabel="Estimate ($000)")
ax[1].hist(out.Error/1000, bins=28, color="teal")
ax[1].axvline(0, ls="--", color="orange")
ax[1].set(xlabel="Error ($000)", ylabel="Homes")
plt.tight_layout()

# Distribution of absolute errors and the three largest prediction errors in the Ames test set.
errors = out['Absolute error']
print(errors.quantile([.50, .90, 1.00]).round(2))
print(out.nlargest(3, 'Absolute error').round(2).to_string(index=False))
print('Number of test homes:', len(errors))

importance = pd.Series(forest.feature_importances_,
                       index=prep.get_feature_names_out())
importance = importance.sort_values().tail(6)
importance.index = [s.split("__")[1] for s in importance.index]
ax = (100*importance).plot.barh(figsize=(6, 2.5), color="steelblue")
ax.set_xlabel("Share of total impurity reduction (%)")
plt.tight_layout()

# Reusing the fitted model for a batch of three homes without retraining.
batch = ts.iloc[:3]
values = app.predict(batch)
print(batch[['Neighborhood','YearBuilt','GrLivArea']])
print('New batch estimates:', values)
print('Original estimates:', pred[:3])
print('Results match:', np.allclose(values, pred[:3]))

# Optional: inspect an individual test property before displaying the charts.
rows = out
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
