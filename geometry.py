import numpy as np


def probabilities(counts, prior, alpha=20.0):
    counts = np.asarray(counts, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    prior = prior / prior.sum()
    return (counts + alpha * prior) / (counts.sum(axis=-1, keepdims=True) + alpha)


def k0(p):
    x = np.sqrt(p)
    return x @ x.T


def interaction(p):
    f = np.sqrt(p)
    return f - f.mean(0, keepdims=True) - f.mean(1, keepdims=True) + f.mean((0, 1), keepdims=True)


def kr(p):
    r = interaction(p)
    x = r.reshape(len(r), -1)
    return x @ x.T / r.shape[1]


def interaction_share(p):
    f = np.sqrt(p)
    return float(np.square(interaction(p)).sum() / max(np.square(f - f.mean((0, 1))).sum(), 1e-30))


def feature_kernel(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(0)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x @ x.T


def agreement(a, b, controls=(), mask=None):
    i, j = np.triu_indices(len(a), 1)
    if mask is not None:
        keep = mask[i, j]
        i, j = i[keep], j[keep]
    if len(i) < 3:
        return float('nan')
    x = np.column_stack((a[i, j], b[i, j])).astype(np.float64)
    c = np.column_stack([np.ones(len(i))] + [z[i, j] for z in controls])
    x -= c @ np.linalg.lstsq(c, x, rcond=None)[0]
    n = np.linalg.norm(x, axis=0)
    if min(n) < 1e-12:
        return float('nan')
    return float(x[:, 0] @ x[:, 1] / (n[0] * n[1]))
