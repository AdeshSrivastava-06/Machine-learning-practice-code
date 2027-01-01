# input data checker
# a model never complains about bad input and it always gives an answer
# if age comes as 250 or a new city name comes that it never saw it still predicts something
# so the answer looks fine but it is wrong and nobody notices
# this checker learns what normal data looks like from the training data
# then it checks new data before the model sees it and gives clear reasons for every problem
# it can be used before model predict in a script or inside an api
# data is the titanic file and required file is titanic.csv with the standard columns

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

CSV_PATH = "titanic.csv"
number_cols = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
text_cols = ["Sex", "Embarked"]

df = pd.read_csv(CSV_PATH)
X = df[number_cols + text_cols]
y = df["Survived"]
X_train, X_new, y_train, y_new = train_test_split(X, y, test_size=0.25, random_state=0)
print("Training rows:", len(X_train), " New rows to check:", len(X_new))

class InputChecker:
    def fit(self, data):
        # learn the normal range of numbers and the known values of text columns
        self.rules = {}
        for col in data.columns:
            missing_allowed = bool(data[col].isna().any())
            if col in number_cols:
                low, high = data[col].min(), data[col].max()
                # keep some extra room so small new values do not raise a false alarm
                room = 0.25 * (high - low)
                new_low = low - room
                # if training data never had a negative value then a negative value is not allowed
                if low >= 0:
                    new_low = max(new_low, 0)
                self.rules[col] = {"kind": "number", "low": new_low, "high": high + room, "missing_allowed": missing_allowed}
            else:
                self.rules[col] = {"kind": "text", "known": set(data[col].dropna().unique()), "missing_allowed": missing_allowed}
        return self

    def check(self, data):
        # return a table with one line for every problem found
        problems = []
        for col, rule in self.rules.items():
            if col not in data.columns:
                problems.append((-1, col, "column is missing", ""))
                continue
            for row, value in data[col].items():
                if pd.isna(value):
                    if not rule["missing_allowed"]:
                        problems.append((row, col, "empty but training data was never empty here", value))
                elif rule["kind"] == "number":
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        problems.append((row, col, "not a number", value))
                        continue
                    if number < rule["low"] or number > rule["high"]:
                        problems.append((row, col, "outside the range seen in training", value))
                elif value not in rule["known"]:
                    problems.append((row, col, "new category", value))
        return pd.DataFrame(problems, columns=["row", "column", "problem", "value"])

checker = InputChecker().fit(X_train)

# step 1 check good data, so we can see the false alarms
clean_problems = checker.check(X_new)
print()
print("Step 1 good new data")
print(f"Rows with a problem: {clean_problems['row'].nunique()} out of {len(X_new)}")
if len(clean_problems) > 0:
    print(clean_problems.head(3).to_string(index=False))

# step 2 spoil some rows on purpose so we know exactly what should be caught
rng = np.random.RandomState(1)
bad = X_new.copy()
bad["Age"] = bad["Age"].astype(object)
mistakes = {
    "Age": [("age 250", lambda: 250, 8), ("age as text", lambda: "twenty", 5)],
    "Fare": [("negative fare", lambda: -50, 5)],
    "Embarked": [("new port", lambda: "X", 8)],
    "Sex": [("wrong spelling", lambda: "Male ", 8)],
    "Pclass": [("class 7", lambda: 7, 5)],
}
spoiled_rows = set()
free_rows = list(bad.index)
rng.shuffle(free_rows)
for col, items in mistakes.items():
    for name, make_value, count in items:
        chosen, free_rows = free_rows[:count], free_rows[count:]
        for r in chosen:
            bad.loc[r, col] = make_value()
        spoiled_rows.update(chosen)

problems = checker.check(bad)
flagged_rows = set(problems["row"])
print()
print("Step 2 data with planted mistakes")
print(f"Rows spoiled on purpose: {len(spoiled_rows)}")
print(f"Spoiled rows caught: {len(spoiled_rows & flagged_rows)}")
print(f"Good rows flagged by mistake: {len(flagged_rows - spoiled_rows)}")
print()
print("Problems found by type")
print(problems.groupby(["column", "problem"]).size().to_string())
print()
print("A few lines of the report")
print(problems.head(5).to_string(index=False))

# step 3 a column that is missing from the whole batch
print()
print("Step 3 batch where the Fare column is missing")
print(checker.check(X_new.drop(columns="Fare")).head(1).to_string(index=False))

# step 4 what happens with and without the checker
# many codes change text to numbers with errors set to coerce and this hides the problem
model = make_pipeline(
    ColumnTransformer([
        ("numbers", SimpleImputer(strategy="median"), number_cols),
        ("text", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), text_cols),
    ]),
    RandomForestClassifier(n_estimators=200, random_state=0),
).fit(X_train, y_train)

model_input = bad.copy()
for col in number_cols:
    model_input[col] = pd.to_numeric(model_input[col], errors="coerce")
without_checker = model.predict(model_input)

ok_rows = [r for r in bad.index if r not in flagged_rows]
with_checker = pd.Series(model.predict(model_input.loc[ok_rows]), index=ok_rows)

print()
print("Step 4 predictions")
print(f"Without the checker the model answered {len(without_checker)} rows, and {len(spoiled_rows)} of them had bad input.")
print(f"With the checker the model answered {len(with_checker)} rows and {len(bad) - len(with_checker)} rows were sent back with a reason.")

print()
print("Summary:")
print("The model gave an answer for every row and never said anything about the bad ones.")
print(f"The checker caught {len(spoiled_rows & flagged_rows)} of the {len(spoiled_rows)} spoiled rows and gave the reason for each.")
print(f"Good rows flagged by mistake in this test were {len(flagged_rows - spoiled_rows)}. A tighter range would catch more mistakes")
print("but it would also flag real rare values, so the room around the range is a choice.")
print("Flagged rows should be sent back or checked by a person and not guessed.")
print("The rules are learned from training data, so they should be saved together with the model.")
