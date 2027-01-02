"""Exact Kemeny aggregation of three rankings of A, B, C and D."""


def kemeny(ballots: list[str]) -> dict:
    """Return minimum total Kendall distance, every optimal first, and order count.

    Let d[x,y] count ballots placing y before x. Fixing x first in S
    incurs sum(d[x,y] for y in S - {x}) plus the optimal cost on S - {x}.
    Minimize over x and sum the suffix counts for every minimizing x.
    These sets of orders are disjoint because their first options differ.
    The empty suffix has cost zero and exactly one order.
    """
    labels = "ABCD"
    if (not isinstance(ballots, (list, tuple)) or len(ballots) != 3 or
            any(not isinstance(b, str) or "".join(sorted(b)) != labels for b in ballots)):
        raise ValueError("Expected three complete permutations of ABCD")

    d = [[sum(b.index(y) < b.index(x) for b in ballots) for y in labels]
         for x in labels]
    # A subset is a bitmask. Clearing a bit always leads to an earlier entry.
    dp = [(0, "", 1)]
    for mask in range(1, 1 << len(labels)):
        members = [i for i in range(len(labels)) if mask & (1 << i)]
        choices = []
        for x in members:
            suffix_cost, _, ways = dp[mask ^ (1 << x)]
            cost = suffix_cost + sum(d[x][y] for y in members if y != x)
            choices.append((cost, labels[x], ways))
        best = min(cost for cost, _, _ in choices)
        firsts = "".join(x for cost, x, _ in choices if cost == best)
        count = sum(ways for cost, _, ways in choices if cost == best)
        dp.append((best, firsts, count))

    cost, winners, orders = dp[-1]
    return {"cost": cost, "winners": winners, "orders": orders}
