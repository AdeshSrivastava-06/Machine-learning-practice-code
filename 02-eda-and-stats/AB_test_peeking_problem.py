# the peeking problem in A/B testing
# real case: a company tests a new button colour on its website for 14 days.
# every morning the team checks the result, and if p < 0.05 they stop and say "we have a winner".
# this sounds fine, but checking again and again gives many chances to get a lucky result.
# so the team will often declare a winner even when the new button is exactly the same as the old one.
# here we simulate this with A/A tests, where both groups are really the same,
# so every winner we find is a false alarm.

import numpy as np
from scipy.stats import norm

rng = np.random.RandomState(42)

SIMS = 5000            # number of fake experiments
DAYS = 14              # length of the test
VISITORS_PER_DAY = 500 # visitors per group per day
BASE_RATE = 0.10       # 10 percent of visitors buy
LIFT_RATE = 0.115      # in the second experiment the new version really gives 11.5 percent
ALPHA = 0.05

def daily_p_values(rate_a, rate_b):
    # simulate the buyers of each group day by day, and keep running totals
    buyers_a = rng.binomial(VISITORS_PER_DAY, rate_a, size=(SIMS, DAYS)).cumsum(axis=1)
    buyers_b = rng.binomial(VISITORS_PER_DAY, rate_b, size=(SIMS, DAYS)).cumsum(axis=1)
    visitors = VISITORS_PER_DAY * np.arange(1, DAYS + 1)
    # two proportion z test, done after every day
    p_a, p_b = buyers_a / visitors, buyers_b / visitors
    pooled = (buyers_a + buyers_b) / (2 * visitors)
    z = (p_a - p_b) / np.sqrt(pooled * (1 - pooled) * (2 / visitors))
    return 2 * norm.sf(np.abs(z))

def results(p_values):
    # three ways of running the test
    once = p_values[:, -1] < ALPHA                      # look only on the last day
    peek = (p_values < ALPHA).any(axis=1)               # stop at the first day with p < 0.05
    fixed_peek = (p_values < ALPHA / DAYS).any(axis=1)  # peek daily, but use a stricter limit
    # average day when peeking stopped (for the tests that stopped early)
    first_day = np.where(p_values < ALPHA, np.arange(1, DAYS + 1), DAYS + 1).min(axis=1)
    stopped_day = first_day[peek].mean() if peek.any() else np.nan
    return once.mean(), peek.mean(), fixed_peek.mean(), stopped_day

# experiment 1: A/A test, no real difference, so every winner is a false alarm
p_aa = daily_p_values(BASE_RATE, BASE_RATE)
once_aa, peek_aa, fixed_aa, day_aa = results(p_aa)

# experiment 2: the new version is really better
p_lift = daily_p_values(BASE_RATE, LIFT_RATE)
once_lift, peek_lift, fixed_lift, day_lift = results(p_lift)

print(f"{SIMS} fake experiments, {DAYS} days, {VISITORS_PER_DAY} visitors per group per day")
print()
print(f"{'How the test is run':42s} {'False alarms':>13s} {'Real lift found':>16s}")
print(f"{'Look only once, on day 14':42s} {once_aa * 100:12.1f}% {once_lift * 100:15.1f}%")
print(f"{'Peek every day, stop at p < 0.05':42s} {peek_aa * 100:12.1f}% {peek_lift * 100:15.1f}%")
print(f"{'Peek every day, stricter limit 0.05 / 14':42s} {fixed_aa * 100:12.1f}% {fixed_lift * 100:15.1f}%")
print()
print("False alarms = A/A tests where a winner was declared. It should be 5 percent or less.")

# show one A/A test where peeking would have declared a winner
lucky = np.where((p_aa < ALPHA).any(axis=1) & (p_aa[:, -1] >= ALPHA))[0]
if len(lucky) > 0:
    path = p_aa[lucky[0]]
    print()
    print("One A/A test where peeking gave a false winner, p-value of each day:")
    print(" ".join(f"{p:.2f}" for p in path))
    print(f"First day with p below 0.05: day {int(np.argmax(path < ALPHA)) + 1}, but on day {DAYS} p was {path[-1]:.2f}.")

print()
print("Summary:")
print(f"Peeking every day gave a false winner in {peek_aa * 100:.0f} percent of A/A tests, not the promised 5 percent.")
print(f"Looking only once gave {once_aa * 100:.1f} percent, which is the correct level.")
print(f"Peeking also found more real lifts ({peek_lift * 100:.0f} percent against {once_lift * 100:.0f} percent),")
print("but only because it counts lucky results as wins too, so those wins cannot be trusted.")
print(f"The stricter limit brought false alarms down to {fixed_aa * 100:.1f} percent, but it found fewer real lifts "
      f"({fixed_lift * 100:.0f} percent), so safe peeking has a price.")
print("So the fix is to decide the test length before starting and look only at the end,")
print("or to use a method made for repeated looks (sequential testing) and not a plain p-value.")
