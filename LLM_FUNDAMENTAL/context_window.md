# Context Window: Token Limitations

The **context window** is the maximum number of tokens a model can consider at once: your prompt, conversation history, retrieved documents, **and** the generated output all count.

```
context_window = input tokens + output tokens
```

## Typical sizes

| Era | Approx. window |
|---|---|
| Early GPT-3 | 2K - 4K |
| GPT-4 class | 8K - 128K |
| Modern long-context models | 200K - 1M+ |

(Check your model's documentation for current limits.)

## Why is it limited?

- Attention cost grows **O(n²)** with length.
- The **KV cache** memory grows linearly with tokens.
- Models are trained up to a certain length and degrade beyond it.

## Common problems

- **Truncation**: old messages get dropped when the limit is hit.
- **Lost in the middle**: models recall the start and end of long prompts better than the middle.
- **Cost and latency** grow with prompt length.

## Strategies to cope

1. **Summarize** older conversation turns.
2. **RAG**: retrieve only relevant chunks instead of pasting everything.
3. **Chunking** documents with overlap.
4. **Sliding window** / rolling memory.
5. **Prompt caching** for repeated prefixes.
6. Put the most important instructions at the **start and end**.

## Counting tokens

```python
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
n = len(enc.encode(prompt))
assert n + max_output_tokens <= CONTEXT_LIMIT
```

## Related topics

[Tokenization](../tokenization) | [Attention](../attention) | [Inference](../inference)
