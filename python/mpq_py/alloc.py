from .codec import effective_bits


def allocate(numels, errs, candidates, target_bits, gs):
    cands = sorted(candidates, key=lambda s: effective_bits(s, gs))
    names = list(numels)
    level = {n: 0 for n in names}
    cost = lambda n, j: numels[n] * effective_bits(cands[j], gs)
    used = sum(cost(n, 0) for n in names)
    budget = target_bits * sum(numels.values())
    while True:
        best, best_score = None, 0.0
        for n in names:
            j = level[n]
            if j + 1 >= len(cands):
                continue
            extra = cost(n, j + 1) - cost(n, j)
            gain = errs[n][cands[j]] - errs[n][cands[j + 1]]
            if extra <= 0 or gain <= 0 or used + extra > budget:
                continue
            if gain / extra > best_score:
                best, best_score = n, gain / extra
        if best is None:
            break
        used += cost(best, level[best] + 1) - cost(best, level[best])
        level[best] += 1
    return {n: cands[level[n]] for n in names}
