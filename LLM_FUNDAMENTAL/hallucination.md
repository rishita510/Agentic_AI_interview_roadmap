# Hallucination: Why It Happens

A **hallucination** is when an LLM produces fluent, confident output that is **false, fabricated, or unsupported** by the source.

## Types

- **Factual**: wrong dates, names, or statistics
- **Fabricated references**: fake papers, URLs, or citations
- **Faithfulness**: contradicts the provided context or document
- **Reasoning**: flawed logic or arithmetic presented confidently

## Why it happens

1. **Objective mismatch**: LLMs are trained to predict *plausible next tokens*, not to verify truth.
2. **Knowledge gaps**: rare or unseen facts get "filled in" with plausible text.
3. **Training data errors**: the model learns misinformation from the data.
4. **Knowledge cutoff**: no awareness of recent events.
5. **Sampling randomness**: high temperature can pick lower-probability, wrong tokens.
6. **Exposure bias and overconfidence**: models rarely say "I don't know" unless trained to.
7. **Ambiguous or leading prompts**: the model follows the premise even when it is false.
8. **Context issues**: relevant information buried in a long context gets ignored.

## Mitigation

| Technique | How it helps |
|---|---|
| **RAG** | Ground answers in retrieved documents |
| **Citations / quotes** | Force the model to point to sources |
| **Lower temperature** | Reduces random drift |
| **Prompting** | "If unsure, say you don't know"; require step-by-step reasoning |
| **Tool use** | Calculator, search, code execution |
| **Self-consistency / verification** | Sample several answers and cross-check, or run a second-pass fact check |
| **Fine-tuning / RLHF** | Reward calibrated, honest answers |
| **Evaluation** | Measure faithfulness (e.g., groundedness checks, LLM-as-judge, human review) |

## Example grounded prompt

```text
Answer using ONLY the context below. If the answer is not in the context,
reply "I don't know."

Context:
{retrieved_chunks}

Question: {question}
```

## Key takeaway

Hallucination can be **reduced, not eliminated**. Design systems that verify, ground, and cite.

## Related topics

[Temperature](../temperature) | [Fine-tuning](../fine-tuning) | [Context Window](../context-window)
