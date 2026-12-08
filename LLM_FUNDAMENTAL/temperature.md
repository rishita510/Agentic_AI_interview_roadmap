# Temperature: Sampling Randomness

Temperature controls how **random or deterministic** the next-token choice is. It rescales the logits before softmax.

$$
P(token_i) = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}
$$

## Effect

| Temperature | Behavior | Use for |
|---|---|---|
| `0` (or very low) | Near-deterministic, picks the top token | Code, extraction, factual Q&A |
| `0.3 - 0.7` | Balanced | General chat, summaries |
| `0.8 - 1.2` | Creative, more varied | Brainstorming, storytelling |
| `> 1.5` | Often incoherent | Rarely useful |

- **Low T** sharpens the distribution (confident tokens dominate).
- **High T** flattens it (unlikely tokens get a real chance).

## Demo

```python
import numpy as np

def softmax_with_temp(logits, T):
    z = np.array(logits) / T
    e = np.exp(z - z.max())
    return e / e.sum()

logits = [4.0, 2.0, 1.0, 0.5]
for T in [0.2, 1.0, 2.0]:
    print(T, softmax_with_temp(logits, T).round(3))
```

## Tips

- `T = 0` does not guarantee identical output every time (GPU and batching nondeterminism).
- Tune **either** temperature **or** top-p, not both aggressively.
- Temperature changes randomness, **not** factual accuracy.

## Related topics

[Top-p](../top-p) | [Inference](../inference) | [Hallucination](../hallucination)
