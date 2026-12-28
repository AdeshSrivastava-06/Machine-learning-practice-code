# simpson's paradox with real data: UC Berkeley graduate admissions, 1973
# real case: a number looks one way for the whole group, but looks the opposite
# when the group is split into smaller groups. this mistake happens in medicine, A/B tests and fairness checks.
# here the whole data says "women were admitted less often than men".
# but when we look at each department separately, women did as well as men or better in most of them.
# why? because the departments are different, and men and women did not apply to the same ones.
# data: the 6 biggest departments (A to F), counts from the study of Bickel, Hammel and O'Connell (1975).

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

# applicants and admitted people in each department
data = pd.DataFrame({
    "Department": list("ABCDEF"),
    "Men_applied": [825, 560, 325, 417, 191, 373],
    "Men_admitted": [512, 353, 120, 138, 53, 22],
    "Women_applied": [108, 25, 593, 375, 393, 341],
    "Women_admitted": [89, 17, 202, 131, 94, 24],
})
data["Men_rate"] = data["Men_admitted"] / data["Men_applied"]
data["Women_rate"] = data["Women_admitted"] / data["Women_applied"]

# step 1: look at the whole data together
men_applied, men_admitted = data["Men_applied"].sum(), data["Men_admitted"].sum()
women_applied, women_admitted = data["Women_applied"].sum(), data["Women_admitted"].sum()
print(f"All departments together")
print(f"Men:   {men_admitted} admitted out of {men_applied} = {men_admitted / men_applied * 100:.1f}%")
print(f"Women: {women_admitted} admitted out of {women_applied} = {women_admitted / women_applied * 100:.1f}%")

# is this gap just luck? a chi-square test checks it
table = [[men_admitted, men_applied - men_admitted], [women_admitted, women_applied - women_admitted]]
p_value = chi2_contingency(table, correction=False)[1]
print(f"p-value of the gap: {p_value:.1e}, so it is not luck")

# step 2: look at every department separately
print()
print("Department by department")
print(f"{'Dept':>4s} {'Men rate':>9s} {'Women rate':>11s} {'Who did better':>15s}")
for _, row in data.iterrows():
    better = "women" if row["Women_rate"] > row["Men_rate"] else "men"
    print(f"{row['Department']:>4s} {row['Men_rate'] * 100:8.0f}% {row['Women_rate'] * 100:10.0f}% {better:>15s}")
women_ahead = (data["Women_rate"] > data["Men_rate"]).sum()
print(f"Women had the higher rate in {women_ahead} of 6 departments.")

# step 3: find out why. look at how hard each department is and who applied to it
data["Dept_rate"] = (data["Men_admitted"] + data["Women_admitted"]) / (data["Men_applied"] + data["Women_applied"])
data["Women_share"] = data["Women_applied"] / (data["Men_applied"] + data["Women_applied"])
print()
print("How hard is each department, and how many applicants were women")
print(f"{'Dept':>4s} {'Admission rate':>15s} {'Women among applicants':>23s}")
for _, row in data.iterrows():
    print(f"{row['Department']:>4s} {row['Dept_rate'] * 100:14.0f}% {row['Women_share'] * 100:22.0f}%")
corr = np.corrcoef(data["Dept_rate"], data["Women_share"])[0, 1]
print(f"Correlation between the two columns: {corr:.2f}")

# step 4: one number that compares men and women after taking the department into account
# this is the Mantel-Haenszel odds ratio. 1.0 means no difference, above 1 means men do better
a = data["Men_admitted"]
b = data["Men_applied"] - a
c = data["Women_admitted"]
d = data["Women_applied"] - c
n = data["Men_applied"] + data["Women_applied"]
crude_ratio = (a.sum() * d.sum()) / (b.sum() * c.sum())
adjusted_ratio = (a * d / n).sum() / (b * c / n).sum()
print()
print(f"Odds ratio, men against women, all data together:   {crude_ratio:.2f}")
print(f"Odds ratio after taking the department into account: {adjusted_ratio:.2f}")

# draw both views
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(["Men", "Women"], [men_admitted / men_applied * 100, women_admitted / women_applied * 100], color=["tab:blue", "tab:orange"])
axes[0].set_title("All departments together")
axes[0].set_ylabel("Admitted (%)")
positions = np.arange(6)
axes[1].bar(positions - 0.2, data["Men_rate"] * 100, width=0.4, label="Men", color="tab:blue")
axes[1].bar(positions + 0.2, data["Women_rate"] * 100, width=0.4, label="Women", color="tab:orange")
axes[1].set_xticks(positions)
axes[1].set_xticklabels(data["Department"])
axes[1].set_title("Department by department")
axes[1].legend()
plt.tight_layout()
plt.show()

print()
print("Summary:")
print(f"Overall, men were admitted {men_admitted / men_applied * 100:.0f}% of the time and women {women_admitted / women_applied * 100:.0f}%.")
print(f"Inside the departments, women did better in {women_ahead} of 6, and the department adjusted odds ratio is {adjusted_ratio:.2f},")
print("which is close to 1, so no big gap is left.")
print("The reason: the easy departments (A and B, over 60% admitted) had few women applicants,")
print("and the hard departments (C to F, about 35% admitted or less) had many. The department was hiding in the whole data.")
print("This does not prove that there was no unfairness anywhere. It shows that the overall gap does not come")
print("from the admission decisions inside departments. Why women applied to the harder departments is a different question.")
print("Lesson: before trusting an average, check whether a third factor (the department here) is mixed into it.")
