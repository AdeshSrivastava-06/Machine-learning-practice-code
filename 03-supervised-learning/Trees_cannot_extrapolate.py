# trees cannot go above what they have seen
# random forest and boosting models split the data into groups and predict the average of a group
# so they can never predict a value higher than the highest value in the training data
# this is a big problem for sales or traffic that keep growing
# the model predicts a flat line while the real numbers keep going up
# a simple fix is to predict the growth compared to last year and not the level itself
# then the growth is multiplied with last years value
# data is the monthly number of airline passengers from 1949 to 1960 and it is the famous box and jenkins data
# we train on 1949 to 1958 and test on 1959 and 1960
# every month is predicted using only data that is at least 12 months old
# the file is read from the internet if flights.csv is not in the folder

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")

URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/flights.csv"
df = pd.read_csv("flights.csv" if os.path.exists("flights.csv") else URL)
names = ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"]
if pd.api.types.is_numeric_dtype(df["month"]):
    df["m"] = df["month"]
else:
    df["m"] = df["month"].map({name: i + 1 for i, name in enumerate(names)})
df["t"] = np.arange(len(df))
df["y"] = df["passengers"]

train = df[df["year"] <= 1958]
test = df[df["year"] >= 1959]
print("Months for training:", len(train), " Months for testing:", len(test))
print(f"Highest value in training: {train['y'].max()}  Highest value in the test period: {test['y'].max()}")

# last years value and how much it grew before, both are known 12 months earlier
df["last_year"] = df["y"].shift(12)
df["growth"] = df["y"] / df["last_year"]
df["previous_growth"] = df["last_year"] / df["y"].shift(24)
fit_rows = df[(df["year"] <= 1958) & df["previous_growth"].notna()]
test_rows = df[df["year"] >= 1959]
actual = test_rows["y"].values

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

def mape(a, b):
    return float(np.mean(np.abs((a - b) / a)) * 100)

predictions = {}

# 1 same month of last year
predictions["Same month last year"] = test_rows["last_year"].values

# 2 and 3 tree models that predict the level directly from time and month
level_features = ["t", "m"]
predictions["Random Forest on the level"] = RandomForestRegressor(
    n_estimators=300, random_state=0).fit(train[level_features], train["y"]).predict(test[level_features])
predictions["Boosting on the level"] = HistGradientBoostingRegressor(
    random_state=0).fit(train[level_features], train["y"]).predict(test[level_features])

# 4 a straight trend with month effects on the log of the numbers
def month_columns(data):
    cols = pd.get_dummies(data["m"], prefix="m")
    return cols.reindex(columns=[f"m_{i}" for i in range(1, 13)], fill_value=0).astype(float)

trend_model = LinearRegression().fit(pd.concat([train[["t"]], month_columns(train)], axis=1), np.log(train["y"]))
predictions["Linear trend on log"] = np.exp(
    trend_model.predict(pd.concat([test[["t"]], month_columns(test)], axis=1)))

# 5 the same random forest but it predicts the growth and not the level
growth_features = ["m", "previous_growth"]
growth_model = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0)
growth_model.fit(fit_rows[growth_features], fit_rows["growth"])
predictions["Random Forest on growth"] = growth_model.predict(test_rows[growth_features]) * test_rows["last_year"].values

# 6 a very simple rule, the usual growth of each month times last years value
usual_growth = fit_rows.groupby("m")["growth"].median()
predictions["Usual growth of the month"] = test_rows["m"].map(usual_growth).values * test_rows["last_year"].values

print()
print(f"{'Method':30s} {'RMSE':>6s} {'MAPE':>7s} {'Highest prediction':>19s}")
scores = {}
for name, pred in predictions.items():
    scores[name] = (rmse(actual, pred), mape(actual, pred), pred.max())
    print(f"{name:30s} {scores[name][0]:6.1f} {scores[name][1]:6.1f}% {scores[name][2]:19.0f}")

# draw the test period
plt.figure(figsize=(10, 4.5))
plt.plot(df["t"], df["y"], color="lightgray", label="All data")
plt.plot(test_rows["t"], actual, color="black", linewidth=2, label="Real")
for name, color in [("Random Forest on the level", "red"), ("Linear trend on log", "tab:blue"), ("Random Forest on growth", "tab:green")]:
    plt.plot(test_rows["t"], predictions[name], color=color, label=name)
plt.axhline(train["y"].max(), color="red", linestyle=":", label="Highest value in training")
plt.title("Forecast of 1959 and 1960")
plt.xlabel("Month number")
plt.ylabel("Passengers")
plt.legend(fontsize=8)
plt.tight_layout()
plt.show()

level = scores["Random Forest on the level"]
growth = scores["Random Forest on growth"]
simple = scores["Usual growth of the month"]
naive = scores["Same month last year"]
best = min(scores, key=lambda k: scores[k][0])
print()
print("Summary:")
print(f"The highest value in training was {train['y'].max()} and the forest on the level never went above {level[2]:.0f},")
print(f"while real passengers reached {test['y'].max()}. It cannot go higher than what it saw.")
print(f"The forest on the level had an error of {level[0]:.0f}, which is worse than just repeating last year ({naive[0]:.0f}).")
print(f"When the same forest predicts the growth, the error falls to {growth[0]:.0f}.")
print(f"The best method here was {best} with an error of {scores[best][0]:.0f}.")
if best == "Usual growth of the month":
    print("This is a very simple rule, not a machine learning model.")
print("With only 120 months of data a simple rule is hard to beat, so always compare a complex model with a simple one.")
print("Linear models can follow a trend but trees cannot, so with growing data give a tree the growth or the change and not the level.")
