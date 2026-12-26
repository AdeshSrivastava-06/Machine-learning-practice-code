# fast similar item search with LSH (locality sensitive hashing)
# real case: a shopping app wants to show "similar products", or a chatbot wants to find the
# document that is closest to a question. every item is a list of numbers (a vector),
# and "similar" means the vectors point in nearly the same direction (cosine similarity).
# the simple way is to compare the query with every item. this is exact, but too slow when there are millions of items.
# LSH idea: draw random lines. for each item, note on which side of every line it falls (0 or 1).
# these 0 and 1 together make a code, and items with the same code go into the same bucket.
# vectors that are close to each other fall on the same side of most lines, so they usually share a bucket.
# for a query we only compare with the items in its buckets, so most of the data is never touched.
# data: digits dataset (1797 images of handwritten digits, every image is a vector of 64 pixels)
# we check how many of the true 5 nearest images LSH finds, and how much of the data it had to compare.

import numpy as np
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
# subtract the average image first, otherwise all images look similar because pixels are never negative
X = X - X.mean(axis=0)
# make every vector length 1, so a dot product is the cosine similarity
X = X / np.linalg.norm(X, axis=1, keepdims=True)
n, dim = X.shape
print("Items:", n, " Numbers per item:", dim)

K = 5
rng = np.random.RandomState(0)
queries = rng.choice(n, 300, replace=False)

# exact search: compare every query with every item
similarity = X @ X.T
np.fill_diagonal(similarity, -1)           # an item should not find itself
exact = np.argsort(-similarity, axis=1)[:, :K]
same_digit_exact = np.mean([(y[exact[q]] == y[q]).mean() for q in queries])
print(f"Exact search: every query is compared with {n - 1} items.")
print(f"Share of the 5 neighbours that show the same digit: {same_digit_exact * 100:.1f}%")

def lsh_search(bits, tables, seed):
    r = np.random.RandomState(seed)
    all_tables = []
    for _ in range(tables):
        lines = r.randn(bits, dim)                         # random lines
        codes = (X @ lines.T > 0).astype(int) @ (1 << np.arange(bits))   # side of each line makes a code
        buckets = {}
        for item, code in enumerate(codes):
            buckets.setdefault(code, []).append(item)
        all_tables.append((lines, buckets))

    recall, compared, same_digit = [], [], []
    for q in queries:
        candidates = set()
        for lines, buckets in all_tables:
            code = int((X[q] @ lines.T > 0).astype(int) @ (1 << np.arange(bits)))
            candidates.update(buckets.get(code, []))
        candidates.discard(q)
        candidates = np.array(sorted(candidates), dtype=int)
        compared.append(len(candidates) / (n - 1))
        if len(candidates) == 0:
            recall.append(0.0)
            same_digit.append(0.0)
            continue
        # only the items in the buckets are compared exactly
        best = candidates[np.argsort(-similarity[q, candidates])[:K]]
        recall.append(len(set(best) & set(exact[q])) / K)
        same_digit.append((y[best] == y[q]).mean())
    return np.mean(recall), np.mean(compared), np.mean(same_digit)

print()
print(f"{'Bits':>5s} {'Tables':>7s} {'True neighbours found':>22s} {'Data compared':>14s} {'Same digit':>11s}")
results = {}
for bits in [4, 8, 12]:
    for tables in [1, 5, 10, 20]:
        # average over 3 random choices of lines, so the result is not just luck
        runs = [lsh_search(bits, tables, seed) for seed in range(3)]
        found, compared, same = np.mean(runs, axis=0)
        results[(bits, tables)] = (found, compared, same)
        print(f"{bits:5d} {tables:7d} {found * 100:21.1f}% {compared * 100:13.1f}% {same * 100:10.1f}%")

# pick the cheapest setting that still finds at least 90 percent of the true neighbours
good = {k: v for k, v in results.items() if v[0] >= 0.9}
print()
print("Summary:")
if good:
    bits, tables = min(good, key=lambda k: good[k][1])
    found, compared, same = good[(bits, tables)]
    print(f"With {bits} bits and {tables} tables LSH found {found * 100:.0f} percent of the true neighbours")
    print(f"while comparing only {compared * 100:.0f} percent of the data ({same * 100:.0f} percent of the results show the same digit).")
else:
    print("No setting found 90 percent of the true neighbours, so more tables or fewer bits are needed.")
print("More tables find more true neighbours but compare more data. More bits make the buckets smaller,")
print("so less data is compared, but close items are more likely to end up in different buckets.")
print("LSH gives a fast answer that can miss some neighbours. That is the price for not checking everything.")
print("Real vector search systems (for chatbots with documents, image search, recommendations) use")
print("this kind of idea, and often other methods such as graphs or clusters, to search millions of items quickly.")
