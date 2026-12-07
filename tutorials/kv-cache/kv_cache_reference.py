#!/usr/bin/env python3
"""Two-layer, single-head causal attention: full-prefix vs incremental KV cache.

Pure Python, deterministic synthetic inputs. This is a correctness experiment,
not a language model or a GPU performance benchmark. No external dependencies.
It includes residual additions, omits LayerNorm/FFN/RoPE, and holds weights fixed.
"""
import math
import random

DIM = 8
LAYERS = 2
RNG = random.Random(12310703)


def matrix():
    return [[RNG.uniform(-0.4, 0.4) for _ in range(DIM)] for _ in range(DIM)]


WEIGHTS = [(matrix(), matrix(), matrix(), matrix()) for _ in range(LAYERS)]
INPUTS = [[RNG.uniform(-1, 1) for _ in range(DIM)] for _ in range(12)]


def project(x, w):
    return [sum(x[i] * w[i][j] for i in range(DIM)) for j in range(DIM)]


def attend(q, keys, values):
    scores = [sum(a * b for a, b in zip(q, k)) / math.sqrt(DIM) for k in keys]
    largest = max(scores)
    weights = [math.exp(s - largest) for s in scores]
    total = sum(weights)
    return [sum(p * v[j] for p, v in zip(weights, values)) / total for j in range(DIM)]


def full_prefix(tokens):
    hidden = [x[:] for x in tokens]
    for wq, wk, wv, wo in WEIGHTS:
        queries = [project(x, wq) for x in hidden]
        keys = [project(x, wk) for x in hidden]
        values = [project(x, wv) for x in hidden]
        hidden = [[a + b for a, b in zip(x, project(attend(queries[t], keys[:t+1], values[:t+1]), wo))]
                  for t, x in enumerate(hidden)]
    return hidden[-1]


class CachedDecoder:
    def __init__(self):
        self.keys = [[] for _ in range(LAYERS)]
        self.values = [[] for _ in range(LAYERS)]

    def step(self, token):
        hidden = token[:]
        for layer, (wq, wk, wv, wo) in enumerate(WEIGHTS):
            query = project(hidden, wq)
            self.keys[layer].append(project(hidden, wk))
            self.values[layer].append(project(hidden, wv))
            output = project(attend(query, self.keys[layer], self.values[layer]), wo)
            hidden = [a + b for a, b in zip(hidden, output)]
        return hidden


def max_error(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def main():
    cache = CachedDecoder()
    errors = []
    for t, token in enumerate(INPUTS):
        cached = cache.step(token)
        full = full_prefix(INPUTS[:t+1])
        errors.append(max_error(cached, full))
        assert len(cache.keys[0]) == t + 1
    error = max(errors)
    assert error < 1e-12, error
    print(f'Cached vs full-prefix max error: {error:.3e}')

    # Edit the prefix, but intentionally retain stale cached state.
    changed = [x[:] for x in INPUTS]
    changed[0][0] += 3.0
    stale = CachedDecoder()
    for token in INPUTS[:-1]:
        stale.step(token)
    stale_error = max_error(stale.step(changed[-1]), full_prefix(changed))
    assert stale_error > 1e-6
    rebuilt = CachedDecoder()
    for token in changed:
        valid_output = rebuilt.step(token)
    assert max_error(valid_output, full_prefix(changed)) < 1e-12
    print(f'Changed prefix invalidates stale cache: PASS (error {stale_error:.3e})')

    # K + V, batch, layers, sequence length, KV heads, head dimension, bytes/value.
    payload = 2 * 1 * 32 * 8192 * 8 * 128 * (16 / 8)
    assert payload == 2**30
    print(f'Memory example: {payload / 2**30:.3f} GiB')
    print('No timing claim: this experiment tests reuse and invalidation semantics.')


if __name__ == '__main__':
    main()
