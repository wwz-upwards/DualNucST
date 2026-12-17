import random
from statistics import mean, median


def wilcoxon_exact(differences):
    """Conditional two-sided sign-permutation distribution of the signed-rank statistic."""
    d = sorted((abs(v), v > 0) for delta in differences if (v := round(delta, 12)) != 0.0)
    if not d:
        return 1.0, 0, 0, 0.0
    ranks, signs, ntied = [], [], 0
    i = 0
    while i < len(d):
        j = i + 1
        while j < len(d) and d[i][0] == d[j][0]:
            j += 1
        # Twice the average rank is integral, even for ties.
        ranks.extend([i + 1 + j] * (j - i))
        signs.extend(sign for _, sign in d[i:j])
        ntied += (j - i) if j - i > 1 else 0
        i = j
    total = sum(ranks)
    positive = sum(r for r, sign in zip(ranks, signs) if sign)
    statistic = min(positive, total - positive)
    counts = [1] + [0] * statistic
    for r in ranks:
        for k in range(statistic, r - 1, -1):
            counts[k] += counts[k - r]
    exact = min(1.0, 2 * sum(counts) / (1 << len(ranks)))
    return exact, len(ranks), ntied, statistic / 2


def holm(values):
    indices = sorted(range(len(values)), key=values.__getitem__)
    corrected = [0.0] * len(values)
    bound = 0.0
    for rank, i in enumerate(indices):
        bound = min(1.0, max(bound, (len(values) - rank) * values[i]))
        corrected[i] = bound
    return corrected


def percentile(values, p):
    k = p * (len(values) - 1)
    i = int(k)
    return values[i] + (k - i) * (values[min(i + 1, len(values) - 1)] - values[i])


def bootstrap_ci(groups, seed=42, repeats=10_000):
    """Patient-paired mean difference. Retain cohort sizes in combined resampling."""
    if not groups or any(not cohort for cohort in groups):
        raise ValueError("Bootstrap strata must be nonempty")
    rng = random.Random(seed)
    n = sum(map(len, groups))
    draws = sorted(sum(sum(rng.choices(group, k=len(group))) for group in groups) / n
                   for _ in range(repeats))
    return percentile(draws, .025), percentile(draws, .975)


def effect(groups):
    d = [v for group in groups for v in group]
    signed = [round(v, 12) for v in d]
    p, n_nonzero, n_tied, w = wilcoxon_exact(d)
    lo, hi = bootstrap_ci(groups)
    return dict(n=len(d), mean_delta=mean(d), median_delta=median(d), ci95_low=lo, ci95_high=hi,
                n_positive=sum(x > 0 for x in signed), n_negative=sum(x < 0 for x in signed),
                n_zero=len(d) - n_nonzero, n_tied_nonzero=n_tied,
                signed_rank_statistic=w, p_exact_two_sided=p)
