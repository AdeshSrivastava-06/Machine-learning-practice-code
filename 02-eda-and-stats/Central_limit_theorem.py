# Central Limit Theorem (CLT) demonstration on a real, very skewed feature.
# The CLT says that the average of many random samples follows a normal
# distribution, even when the original data does not, and that the spread of
# these averages (the standard error) is the original standard deviation
# divided by the square root of the sample size.
# Data: the "area error" feature of the Breast Cancer dataset (569 values,
# strongly right skewed). These 569 values are treated as the population.
# For each sample size n, 5000 random samples are drawn and their means are
# collected. Then the means are compared with what the theory predicts.

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import skew
from sklearn.datasets import load_breast_cancer

X, _ = load_breast_cancer(return_X_y=True, as_frame=True)
population = X["area error"].to_numpy()
mu, sigma = population.mean(), population.std()
print("Population: 'area error', 569 values")
print(f"Mean {mu:.2f}, standard deviation {sigma:.2f}, skewness {skew(population):.2f}")
print()

rng = np.random.RandomState(42)
SAMPLES = 5000
sizes = [1, 2, 5, 10, 30, 100]

print(f"{'n':>4s} {'Mean of means':>14s} {'Std of means':>13s} {'Theory':>8s} {'Skewness':>9s} {'Left tail':>10s} {'Right tail':>11s}")
results = {}
for n in sizes:
    # Each row is one random sample of size n, drawn with replacement
    means = rng.choice(population, size=(SAMPLES, n), replace=True).mean(axis=1)
    standard_error = sigma / np.sqrt(n)
    # For a normal distribution, 2.5 percent of the means lie below mu - 1.96 SE
    # and 2.5 percent lie above mu + 1.96 SE. A skewed distribution is lopsided.
    left = np.mean(means < mu - 1.96 * standard_error)
    right = np.mean(means > mu + 1.96 * standard_error)
    results[n] = (means, skew(means), left, right)
    print(f"{n:4d} {means.mean():14.2f} {means.std():13.2f} {standard_error:8.2f} "
          f"{skew(means):9.2f} {left * 100:9.1f}% {right * 100:10.1f}%")

# Plot the distribution of the sample means for four sample sizes
fig, axes = plt.subplots(1, 4, figsize=(16, 3.5), sharey=False)
for ax, n in zip(axes, [1, 5, 30, 100]):
    ax.hist(results[n][0], bins=40, color="tab:blue", alpha=0.8)
    ax.axvline(mu, color="red", linestyle="--")
    ax.set_title(f"Sample size {n}")
    ax.set_xlabel("Sample mean")
fig.suptitle("Distribution of sample means (red line is the population mean)")
plt.tight_layout()
plt.show()

# Summary
print()
print("Summary:")
print(f"The population is very skewed ({skew(population):.2f}), but the skewness of the sample means "
      f"falls to {results[30][1]:.2f} at n = 30 and {results[100][1]:.2f} at n = 100.")
print("The standard deviation of the means matches sigma divided by the square root of n.")
print(f"Beyond 1.96 standard errors, a normal distribution has 2.5 percent in each tail. At n = 1 the tails are")
print(f"{results[1][2] * 100:.1f} percent (left) and {results[1][3] * 100:.1f} percent (right), very lopsided. At n = 100 they are "
      f"{results[100][2] * 100:.1f} and {results[100][3] * 100:.1f} percent.")
if results[30][1] > 0.3:
    print(f"The common rule of thumb n = 30 is only rough: the means are still skewed ({results[30][1]:.2f})")
    print("at n = 30 for this very skewed feature, so more data is needed.")
print("The mean of the sample means stays equal to the population mean for every n.")
