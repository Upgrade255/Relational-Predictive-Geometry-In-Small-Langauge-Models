import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from geometry import agreement, feature_kernel, interaction_share, k0, kr, probabilities
from model import LM


def words(path):
    return re.findall(r"\w+|[^\w\s]", Path(path).read_text(encoding='utf-8').lower())


def encode(tokens, vocab):
    return np.fromiter((vocab.get(t, 0) for t in tokens), dtype=np.int64, count=len(tokens))


def bigrams(x, v):
    return np.bincount(x[:-1] * v + x[1:], minlength=v*v).reshape(v, v)


def history_codes(x, v, length):
    if length == 1:
        return x
    return x[:-1] * v + x[1:]


def grid_counts(x, v, length, histories, actions):
    ids = history_codes(x, v, length)
    hmap = np.full(v**length, -1, dtype=np.int64)
    hmap[histories] = np.arange(len(histories))
    amap = np.full(v, -1, dtype=np.int64)
    amap[actions] = np.arange(len(actions))
    h = hmap[ids[:-2]]
    a = amap[x[length:-1]]
    y = x[length+1:]
    good = (h >= 0) & (a >= 0)
    shape = (len(histories), len(actions), v)
    return np.bincount((h[good] * len(actions) + a[good]) * v + y[good], minlength=np.prod(shape)).reshape(shape)


def history_counts(x, v, length, histories):
    ids = history_codes(x, v, length)
    hmap = np.full(v**length, -1, dtype=np.int64)
    hmap[histories] = np.arange(len(histories))
    h = hmap[ids[:-1]]
    good = h >= 0
    return np.bincount(h[good] * v + x[length:][good], minlength=len(histories)*v).reshape(len(histories), v)


def select_grid(x, v, args):
    length = args.history
    counts = np.bincount(history_codes(x, v, length), minlength=v**length)
    order = np.argsort(-counts, kind='stable')
    order = [int(i) for i in order if counts[i] and i % v and (length == 1 or i // v)]
    candidates = np.array(order[:args.histories*8], dtype=np.int64)
    actions = np.argsort(-np.bincount(x, minlength=v), kind='stable')
    actions = actions[actions != 0][:args.actions]
    cells = grid_counts(x, v, length, candidates, actions).sum(-1)
    histories = candidates[(cells >= args.min_cell).all(1)][:args.histories]
    if len(histories) < 4 or len(actions) < 2:
        raise ValueError('Insufficient common support: use more count text, fewer actions, or --history 1 / --min-cell 1.')
    h = histories[:, None] if length == 1 else np.column_stack((histories // v, histories % v))
    return histories, actions, h


def reference(count, probe, v, args):
    rng = np.random.default_rng(args.data_seed)
    a, b = np.array_split(count, 2)
    history_ids, actions, histories = select_grid(a, v, args)
    grids = [grid_counts(x, v, args.history, history_ids, actions) for x in (a, b)]
    hs = [history_counts(x, v, args.history, history_ids) for x in (a, b)]
    priors = [np.bincount(x, minlength=v).astype(float) + 1 for x in (a, b, count)]
    p = [probabilities(z, q, args.grid_smoothing) for z, q in zip(grids, priors)]
    ph = probabilities(hs[0] + hs[1], priors[2], args.grid_smoothing)
    pg = probabilities(grids[0] + grids[1], priors[2], args.grid_smoothing)
    bg = bigrams(count, v)
    token_p = probabilities(bg, priors[2], args.smoothing)
    freq = bg.sum(1)
    order = np.argsort(freq[1:], kind='stable') + 1
    perm = np.arange(v)
    for chunk in np.array_split(order, max(1, len(order)//8)):
        if len(chunk) > 1:
            perm[chunk] = np.roll(chunk, 1)
    window = args.window
    n = min(args.probe_windows, len(probe)//window)
    starts = rng.choice(len(probe)//window, n, replace=False)*window
    windows = probe[starts[:, None] + np.arange(window)]
    positions = np.stack([rng.choice(np.arange(1, window), min(args.places_per_window, window-1), replace=False) for _ in windows])
    wi = np.repeat(np.arange(n), positions.shape[1])
    pi = positions.ravel()
    keep = windows[wi, pi] != 0
    wi, pi = wi[keep], pi[keep]
    t = windows[wi, pi]
    prev = windows[wi, pi-1]
    if len(t) < 4 or len(np.unique(t)) < 3:
        raise ValueError('Probe text has too few known, distinct tokens.')
    logf = np.log1p(freq[t])
    controls = [(prev[:, None] == prev).astype(float), (wi[:, None] == wi).astype(float), logf[:, None]+logf, np.abs(logf[:, None]-logf)]
    mask = t[:, None] != t
    info = dict(histories=len(histories), actions=len(actions), probe_places=len(t),
                min_cell_first=int(grids[0].sum(-1).min()), min_cell_second=int(grids[1].sum(-1).min()),
                empty_cells_second=int((grids[1].sum(-1)==0).sum()),
                text_kr_split_agreement=agreement(kr(p[0]), kr(p[1])),
                text_kr_interaction_share=interaction_share(pg))
    return dict(histories=histories, actions=actions, windows=windows, wi=wi, pi=pi, controls=controls, mask=mask,
                text_kstar=k0(token_p[t]), shuffled_kstar=k0(token_p[perm[t]]), text_k0=k0(ph), text_kr=kr(pg), info=info)


@torch.no_grad()
def evaluate(model, ref, device, batch):
    model.eval()
    features = {}
    for start in range(0, len(ref['windows']), batch):
        x = torch.as_tensor(ref['windows'][start:start+batch], device=device)
        _, states = model(x, capture=True)
        select = (ref['wi'] >= start) & (ref['wi'] < start+batch)
        wi = torch.as_tensor(ref['wi'][select]-start, device=device)
        pi = torch.as_tensor(ref['pi'][select], device=device)
        for key, value in states.items():
            features.setdefault(key, []).append(value[wi, pi].cpu().numpy())
    results = {}
    for name, chunks in features.items():
        k = feature_kernel(np.concatenate(chunks))
        results[name+'_kstar'] = agreement(k, ref['text_kstar'], ref['controls'], ref['mask'])
        results[name+'_shuffled'] = agreement(k, ref['shuffled_kstar'], ref['controls'], ref['mask'])
    h, a = ref['histories'], ref['actions']
    ha = np.column_stack((np.repeat(h, len(a), axis=0), np.tile(a, len(h))))

    def predict(x):
        return np.concatenate([model(torch.as_tensor(x[i:i+batch], device=device))[:, -1].softmax(-1).cpu().numpy() for i in range(0, len(x), batch)])

    model_k0 = k0(predict(h))
    p = predict(ha).reshape(len(h), len(a), -1)
    model_kr = kr(p)
    results.update(k0=agreement(model_k0, ref['text_k0']), kr=agreement(model_kr, ref['text_kr']),
                   kr_given_text_k0=agreement(model_kr, ref['text_kr'], [ref['text_k0']]),
                   kr_given_both_k0=agreement(model_kr, ref['text_kr'], [ref['text_k0'], model_k0]),
                   model_interaction_share=interaction_share(p))
    model.train()
    return results


def main():
    p = argparse.ArgumentParser()
    for name in ('train', 'count', 'probe'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--out', default='results')
    p.add_argument('--device', default='auto')
    p.add_argument('--checkpoints', default='0,100,150,200,1000,8000')
    for name, default in dict(vocab=512, window=32, width=256, heads=4, layers=4, hidden=256, batch=32, history=1, histories=64, actions=16, min_cell=5, probe_windows=128, places_per_window=8, seed=2, data_seed=17).items():
        p.add_argument('--'+name.replace('_','-'), type=int, default=default)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--smoothing', type=float, default=20.)
    p.add_argument('--grid-smoothing', type=float, default=1.)
    args = p.parse_args()
    checkpoints = sorted(set(map(int, args.checkpoints.split(','))) | {0})
    if min(checkpoints) < 0 or args.history not in (1, 2) or args.window < 3 or args.width % args.heads or args.smoothing <= 0 or args.grid_smoothing <= 0:
        p.error('Invalid checkpoints, history (1 or 2), window, width/heads, or smoothing.')
    paths = [Path(getattr(args, name)) for name in ('train', 'count', 'probe')]
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    if len(set(hashes)) != 3:
        p.error('Train, count and probe must be separate corpora.')
    train_words = words(paths[0])
    vocab = {word: i+1 for i, (word, _) in enumerate(Counter(train_words).most_common(args.vocab-1))}
    train = encode(train_words, vocab)
    del train_words
    count, probe = [encode(words(path), vocab) for path in paths[1:]]
    if min(len(train), len(count), len(probe)) <= args.window+1:
        p.error('Each input must contain more than one window of tokens.')
    v = len(vocab)+1
    ref = reference(count, probe, v, args)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.data_seed)
    model = LM(v, args.window, args.width, args.heads, args.layers, args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(config={k: v for k, v in vars(args).items() if k not in ('train', 'count', 'probe')}, corpus_sha256=hashes,
                token_counts=[len(train),len(count),len(probe)], vocab_size=v, oov_rates=[float((x==0).mean()) for x in (train,count,probe)], **ref['info'])
    meta = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in meta.items()}
    (out/'reference.json').write_text(json.dumps(meta, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(ref['info'], indent=2), flush=True)
    loss = None
    with (out/'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = None
        for step in range(checkpoints[-1]+1):
            if step:
                starts = rng.integers(0, len(train)-args.window, size=args.batch)
                z = torch.as_tensor(train[starts[:,None]+np.arange(args.window+1)], device=device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(z[:, :-1])
                loss = F.cross_entropy(logits.flatten(0, 1), z[:, 1:].reshape(-1))
                loss.backward()
                optimizer.step()
            if step in checkpoints:
                row = dict(step=step, train_batch_loss_nats=None if loss is None else float(loss.detach()), **evaluate(model, ref, device, args.batch))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
