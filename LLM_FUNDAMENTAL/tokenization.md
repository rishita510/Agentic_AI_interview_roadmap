# Tokenization: BPE and Token IDs

LLMs don't read text. They read **integers**. Tokenization converts text into a sequence of token IDs.

```
"Hello world" -> ["Hello", " world"] -> [9906, 1917]
```

## Why not characters or words?

| Level | Problem |
|---|---|
| Characters | Sequences too long, weak semantics per token |
| Words | Huge vocabulary, can't handle unseen words |
| **Subwords** | Balanced: handles rare words by splitting them |

## Byte Pair Encoding (BPE)

1. Start with a base vocabulary (characters or bytes).
2. Count the most frequent adjacent pair of symbols.
3. Merge that pair into a new token.
4. Repeat until the target vocabulary size is reached.

Example: `l o w e r` -> frequent pair `l o` -> `lo w e r` -> `lo w` -> `low e r` -> `low er`

## Other algorithms

- **WordPiece** (BERT)
- **Unigram / SentencePiece** (T5, Llama)
- **Byte-level BPE** (GPT-2/3/4): never hits an "unknown" token

## Try it

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")
ids = enc.encode("Tokenization is fun!")
print(ids)              # token IDs
print(enc.decode(ids))  # round trip
print(len(ids))         # token count
```

## Practical implications

- **Cost and limits** are measured in tokens, not words (about 1 token ≈ 4 English characters).
- Non-English text and code often use more tokens.
- Tokenization quirks explain failures on spelling, counting letters, and arithmetic.
- Special tokens: `<bos>`, `<eos>`, `<pad>`, chat-role markers.

## Related topics

[Embeddings](../embeddings) | [Context Window](../context-window)
