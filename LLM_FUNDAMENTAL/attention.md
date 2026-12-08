# Attention: Self-Attention and Multi-Head Attention

Attention lets a model decide **which other tokens matter** when building the representation of a token.

## Self-attention

Each token is projected into three vectors:

- **Query (Q)**: what am I looking for?
- **Key (K)**: what do I contain?
- **Value (V)**: what information do I pass on?

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

**Steps**
1. Compute scores: `Q @ K.T`
2. Scale by `sqrt(d_k)` to keep gradients stable
3. Apply a causal mask (decoder models) so tokens can't see the future
4. Softmax turns scores into weights
5. Multiply the weights by `V` to get the output

## Minimal implementation

```python
import numpy as np

def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def self_attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)
    if mask is not None:
        scores = np.where(mask, scores, -1e9)
    return softmax(scores) @ V
```

## Multi-head attention

Instead of one attention operation, run `h` of them in parallel, each with its own Q/K/V projections. Each head can learn a different relationship, such as syntax, coreference, or position.

```
heads = [Attention(Q·Wq_i, K·Wk_i, V·Wv_i) for i in range(h)]
output = Concat(heads) · W_o
```

## Variants used in practice

- **Causal / masked attention**: GPT-style models
- **Cross-attention**: decoder attends to encoder output
- **MQA / GQA**: share K/V across heads to shrink the KV cache
- **FlashAttention**: memory-efficient exact attention kernel

## Complexity

Standard attention is **O(n²)** in sequence length, which is why long context is expensive.

## Related topics

[Transformer](../transformer) | [Context Window](../context-window)
