# Top-p: Nucleus Sampling

Top-p (nucleus) sampling restricts sampling to the **smallest set of tokens whose cumulative probability >= p**, then renormalizes and samples from that set.

## Example (p = 0.9)

| Token | Prob | Cumulative |
|---|---|---|
| the | 0.50 | 0.50 |
| a | 0.25 | 0.75 |
| this | 0.12 | 0.87 |
| that | 0.06 | 0.93 <- cutoff reached |
| ... | ... | excluded |

Only `the, a, this, that` stay in the pool.

## Why it's better than plain top-k

- **Top-k** always keeps a fixed `k` tokens, which is too many when the model is confident and too few when it is uncertain.
- **Top-p** adapts: the pool shrinks when the model is sure and grows when it is not.

## Implementation

```python
import numpy as np

def top_p_sample(probs, p=0.9):
    idx = np.argsort(probs)[::-1]
    sorted_probs = probs[idx]
    cum = np.cumsum(sorted_probs)
    cutoff = np.searchsorted(cum, p) + 1
    keep = idx[:cutoff]
    kept_probs = probs[keep] / probs[keep].sum()
    return np.random.choice(keep, p=kept_probs)
```

## Typical values

| p | Effect |
|---|---|
| 0.1 - 0.5 | Very focused |
| 0.8 - 0.95 | Common default range |
| 1.0 | Disabled (full distribution) |

## Tips

- Commonly combined: `temperature` + `top_p` (or `top_k`).
- Many providers recommend changing **one** of temperature / top-p, not both.

## Related topics

[Temperature](../temperature) | [Inference](../inference)
