# Inference: How Models Generate Responses

Inference is the process of using a trained model to produce output. LLMs generate text **autoregressively**: one token at a time, each conditioned on all previous tokens.

## Generation loop

```
1. Tokenize prompt -> token IDs
2. Forward pass through the Transformer -> logits for next token
3. Apply sampling (temperature, top-p, top-k) -> pick a token
4. Append token to the sequence
5. Repeat until <eos> or max_tokens
6. Detokenize -> text
```

## Two phases

| Phase | What happens | Bottleneck |
|---|---|---|
| **Prefill** | Process the entire prompt in parallel | Compute-bound |
| **Decode** | Generate tokens one by one | Memory-bandwidth-bound |

## KV cache

Keys and Values for past tokens are cached so they are not recomputed at every step. This speeds up decoding a lot but uses memory that grows with context length.

## Decoding strategies

- **Greedy**: always pick the highest-probability token
- **Beam search**: track several candidate sequences
- **Sampling**: temperature, top-k, top-p
- **Stop conditions**: `max_new_tokens`, stop sequences, EOS token

## Example

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained("your-model")
model = AutoModelForCausalLM.from_pretrained("your-model")

inputs = tok("Explain attention in one line:", return_tensors="pt")
out = model.generate(
    **inputs,
    max_new_tokens=60,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
)
print(tok.decode(out[0], skip_special_tokens=True))
```

## Performance metrics

- **TTFT**: time to first token
- **Tokens/sec**: decoding throughput
- **Latency and cost** per request

## Optimization techniques

- Quantization (INT8 / INT4)
- Batching and continuous batching (vLLM)
- FlashAttention and PagedAttention
- Speculative decoding
- Prompt caching
- Model distillation

## Related topics

[Temperature](../temperature) | [Top-p](../top-p) | [Context Window](../context-window) | [Transformer](../transformer)
