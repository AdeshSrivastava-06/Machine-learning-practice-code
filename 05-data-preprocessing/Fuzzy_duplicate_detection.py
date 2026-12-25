# finding duplicate records when the spelling is different
# real case: a company has a customer list where the same person was entered many times.
# "Rahul Sharma", "rahul sharma ", "Rahul Shrma" are all the same person, but a normal duplicate check
# sees three different rows. this is a big problem in customer lists, bank records and hospital records.
# idea: cut every name into small pieces of 2 or 3 letters (for example "sha", "har", "arm"),
# and compare how many pieces two names share. names with a typo still share most of their pieces.
# data: 400 real passenger names from the Titanic file.
# to check our method, we add 150 messy copies of some names ourselves,
# so we know exactly which pairs are the true duplicates.
# required file: titanic.csv with the standard Kaggle columns

import re
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

CSV_PATH = "titanic.csv"

df = pd.read_csv(CSV_PATH)
if "Name" not in df.columns:
    raise SystemExit(f"Column Name not found in {CSV_PATH}")

rng = np.random.RandomState(0)
names = df["Name"].drop_duplicates().sample(400, random_state=0).tolist()

# step 1: make messy copies of 150 names, like a person typing the name again by hand
def make_messy(name):
    text = name
    for _ in range(rng.randint(1, 3)):
        choice = rng.choice(["typo", "drop", "swap", "upper", "spaces", "title"])
        pos = rng.randint(1, max(2, len(text) - 2))
        if choice == "typo":
            text = text[:pos] + rng.choice(list("abcdefghijklmnopqrstuvwxyz")) + text[pos + 1:]
        elif choice == "drop":
            text = text[:pos] + text[pos + 1:]
        elif choice == "swap":
            text = text[:pos] + text[pos + 1] + text[pos] + text[pos + 2:]
        elif choice == "upper":
            text = text.upper()
        elif choice == "spaces":
            text = "  " + text.replace(", ", " ,") + " "
        else:
            text = re.sub(r"\b(Mr|Mrs|Miss|Master)\.\s*", "", text)
    return text

copied = rng.choice(len(names), 150, replace=False)
records = list(names) + [make_messy(names[i]) for i in copied]
# true pairs: record number i is the original, record number 400 + k is the copy of names[copied[k]]
true_pairs = {(int(i), 400 + k) for k, i in enumerate(copied)}
print("Records:", len(records), " True duplicate pairs hidden inside:", len(true_pairs))

# step 2: the simple check, which only works if the text is exactly the same after cleaning
def clean(text):
    return re.sub(r"[^a-z ]", "", text.lower()).strip()

cleaned = [clean(r) for r in records]
exact = {(i, j) for i in range(len(records)) for j in range(i + 1, len(records)) if cleaned[i] == cleaned[j]}

# step 3: compare the small pieces of letters (character n-grams) of every pair of names
vectors = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3)).fit_transform(cleaned)
similarity = (vectors @ vectors.T).toarray()
np.fill_diagonal(similarity, 0)
upper = np.triu(similarity)

def score(pairs):
    found = len(pairs & true_pairs)
    precision = found / len(pairs) if pairs else 0
    recall = found / len(true_pairs)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return precision, recall, f1

print()
print(f"{'Method':32s} {'Pairs found':>12s} {'Precision':>10s} {'Recall':>8s} {'F1':>6s}")
p, r, f = score(exact)
print(f"{'Exact match after cleaning':32s} {len(exact):12d} {p:10.2f} {r:8.2f} {f:6.2f}")
results = {}
for limit in [0.5, 0.6, 0.7, 0.8, 0.9]:
    pairs = {(int(i), int(j)) for i, j in zip(*np.where(upper >= limit))}
    results[limit] = (pairs, *score(pairs))
    p, r, f = results[limit][1:]
    print(f"{f'Similarity at least {limit}':32s} {len(pairs):12d} {p:10.2f} {r:8.2f} {f:6.2f}")

best = max(results, key=lambda k: results[k][3])
pairs = results[best][0]

# step 4: look at some results with the best limit
def show(title, items):
    print()
    print(title)
    for i, j in items:
        print(f"  {records[i].strip()[:42]:44s} | {records[j].strip()[:42]}  ({similarity[i, j]:.2f})")

show(f"Correct matches (limit {best})", sorted(pairs & true_pairs)[:4])
wrong = sorted(pairs - true_pairs)
show("Wrong matches (different people)", wrong[:4])
missed = sorted(true_pairs - pairs)
show("Missed duplicates", missed[:3])

# step 5: put the matched records into groups
graph = csr_matrix((np.ones(len(pairs)), ([i for i, j in pairs], [j for i, j in pairs])), shape=(len(records),) * 2)
n_groups, group_id = connected_components(graph, directed=False)
sizes = np.bincount(group_id)
print()
print(f"The {len(records)} records form {n_groups} groups, so {len(records) - n_groups} records are marked as repeats.")
print(f"The real number of repeats is {len(true_pairs)}.")

print()
print("Summary:")
print(f"Exact matching found only {score(exact)[1] * 100:.0f} percent of the duplicates, because most copies have typos.")
print(f"Comparing pieces of letters with a limit of {best} found {results[best][2] * 100:.0f} percent, "
      f"and {results[best][1] * 100:.0f} percent of its matches were right.")
print("A low limit finds more duplicates but also joins different people. A high limit is safer but misses more.")
print("The wrong matches are often family members, for example a husband and wife who share the")
print("surname and the husband's name, so in real projects a person checks the uncertain pairs")
print("before records are merged.")
print("Here the best limit was chosen using the known true pairs. In a real project they are not")
print("known, so the limit is chosen by checking a sample of pairs by hand.")
print("For millions of records, names are compared only inside small blocks (for example the same")
print("first letter or the same city), because comparing every pair would take too long.")
