# Transformer: Architecture and Working

The Transformer is the neural network architecture behind modern LLMs (GPT, Claude, Llama, BERT). Introduced in *"Attention Is All You Need"* (Vaswani et al., 2017), it replaced recurrent networks (RNN/LSTM) by processing all tokens in parallel using attention.

## Why it replaced RNNs

| RNN / LSTM | Transformer |
|---|---|
| Processes tokens one by one | Processes all tokens in parallel |
| Struggles with long-range dependencies | Attention connects any two tokens directly |
| Slow to train | Highly parallelizable on GPUs |

## High-level architecture

```
Input text -> Tokenizer -> Embeddings + Positional Encoding
           -> [ Transformer Block ] x N
           -> Linear + Softmax -> Next-token probabilities
```

## Inside one Transformer block

1. **Multi-Head Self-Attention**: each token looks at other tokens to gather context.
2. **Add & LayerNorm**: residual connection plus normalization for stable training.
3. **Feed-Forward Network (FFN)**: a position-wise MLP that transforms each token's representation.
4. **Add & LayerNorm** again.

## Variants

- **Encoder-only** (BERT): understanding tasks such as classification and NER.
- **Decoder-only** (GPT, Llama, Claude): text generation. Uses *causal masking* so a token only sees earlier tokens.
- **Encoder-decoder** (T5, original Transformer): translation and summarization.

## Positional encoding

Attention has no built-in sense of order, so position information is added to the embeddings. Examples: sinusoidal, learned, and RoPE (used in Llama).

## How a decoder-only model generates text

1. Tokenize the prompt.
2. Pass it through N Transformer blocks.
3. Take the output at the last position and convert it to a probability distribution over the vocabulary.
4. Sample the next token, append it, and repeat.

## Key hyperparameters

`n_layers`, `d_model` (hidden size), `n_heads`, `d_ff` (FFN size), `vocab_size`, `context_length`.

## Related topics

[Attention](../attention) | [Tokenization](../tokenization) | [Embeddings](../embeddings) | [Inference](../inference)

## References

- Vaswani et al., 2017: *Attention Is All You Need*
- Jay Alammar: *The Illustrated Transformer*
