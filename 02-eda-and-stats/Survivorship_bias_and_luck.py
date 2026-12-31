# survivorship bias and luck
# we only see the winners that are still around and the failures quietly disappear
# a list of mutual funds only shows funds that are still open
# a book about rich founders only shows the ones who made it
# so the average of what we see looks much better than the truth
# there is a second trap which is luck
# if many people play a game some will win many times just by chance
# here we make 5000 funds and every fund is exactly the same
# each year every fund gets a random return with an average of 6 percent
# so nobody has any skill and we know the true average
# a fund is closed after any year where it loses more than 15 percent
# this is a simulation and not real market data

import numpy as np

rng = np.random.RandomState(0)

FUNDS = 5000
YEARS = 10
CLOSE_BELOW = -0.15
returns = rng.normal(0.06, 0.15, size=(FUNDS, YEARS))
growth = np.cumprod(1 + returns, axis=1)

# find the year in which each fund is closed
bad_year = returns < CLOSE_BELOW
closed_year = np.where(bad_year.any(axis=1), bad_year.argmax(axis=1) + 1, YEARS + 1)
alive = closed_year > YEARS

print(f"Funds: {FUNDS}  Years: {YEARS}  Every fund has the same average return of 6 percent")
print(f"Funds closed in 10 years: {(~alive).sum()} ({(~alive).mean() * 100:.0f}%)")

# part 1 what a list of surviving funds shows against the truth
print()
print("Part 1 the list of surviving funds")
print(f"{'':36s} {'True picture':>13s} {'Survivors only':>15s}")
print(f"{'Average return per year':36s} {returns.mean() * 100:12.1f}% {returns[alive].mean() * 100:14.1f}%")
print(f"{'100 rupees after 10 years becomes':36s} {growth[:, -1].mean() * 100:13.0f} {growth[alive, -1].mean() * 100:15.0f}")

# part 2 do the star funds keep winning
# we look at funds that are alive after 5 years and take the best 10 percent
alive5 = np.where(closed_year > 5)[0]
first5 = growth[alive5, 4] ** (1 / 5) - 1
star_count = len(alive5) // 10
stars = alive5[np.argsort(-first5)[:star_count]]
others = np.setdiff1d(alive5, stars)
next5 = (growth[:, 9] / growth[:, 4]) ** (1 / 5) - 1
stars_next = alive5[np.argsort(-next5[alive5])[:star_count]]
repeat = len(set(stars) & set(stars_next)) / star_count

print()
print("Part 2 the star funds of the first 5 years")
print(f"{'':32s} {'Years 1 to 5':>13s} {'Years 6 to 10':>14s}")
print(f"{'Star funds (best 10 percent)':32s} {((growth[stars, 4] ** (1 / 5) - 1).mean()) * 100:12.1f}% {returns[stars, 5:].mean() * 100:13.1f}%")
print(f"{'All other funds':32s} {((growth[others, 4] ** (1 / 5) - 1).mean()) * 100:12.1f}% {returns[others, 5:].mean() * 100:13.1f}%")
print(f"Share of star funds that are again in the best 10 percent in years 6 to 10: {repeat * 100:.0f}%")

# part 3 the best fund of all
# only funds that were open for all 10 years have a 10 year record
cagr10 = growth[alive, -1] ** (1 / YEARS) - 1
print()
print("Part 3 the best fund after 10 years")
print(f"Best fund earned {cagr10.max() * 100:.0f} percent a year, and {(cagr10 > 0.15).sum()} funds earned more than 15 percent a year.")
print("All of them have exactly the same skill, which is none.")

print()
print("Summary:")
print(f"A list of survivors shows {returns[alive].mean() * 100:.1f} percent a year and the truth is {returns.mean() * 100:.1f} percent.")
print(f"The star funds earned {((growth[stars, 4] ** (1 / 5) - 1).mean()) * 100:.0f} percent a year at first and then only {returns[stars, 5:].mean() * 100:.1f} percent, the same as everyone else.")
print(f"Only {repeat * 100:.0f} percent of them stayed on top, which is what pure chance gives.")
print("So a great past record does not prove skill when many players are in the game.")
print("Before trusting a success story ask how many tried and failed and where they are now.")
print("This is a simulation, so real funds may also have some real skill, but the same traps are there.")
