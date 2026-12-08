# RAG Evaluation

> "If you can't measure it, you can't improve it." RAG has **two components** (retriever and generator), so evaluate them **separately and together**.

```
Question -> [ RETRIEVER ] -> Contexts -> [ GENERATOR ] -> Answer

Retriever metrics: Context Precision, Context Recall, Recall@K, MRR, nDCG
Generator metrics: Faithfulness, Answer Relevancy
End-to-end:        Answer correctness vs ground truth
```

## The data each metric needs

| Item | Meaning |
|---|---|
| `question` (user_input) | The query |
| `contexts` (retrieved_contexts) | Chunks the retriever returned |
| `answer` (response) | LLM's generated answer |
| `ground_truth` (reference) | Human-verified correct answer |

---

## 1. Faithfulness (generation: is it grounded?)

**Does the answer contain only claims supported by the retrieved context?** Measures hallucination.

$$
\text{Faithfulness} = \frac{\#\text{claims in answer supported by context}}{\#\text{claims in answer}}
$$

**How it's computed (LLM-based):**
1. Break the answer into atomic claims
2. For each claim, check if it can be inferred from the context
3. Compute the ratio

**Example**
- Context: "Einstein was born in Germany in 1879."
- Answer: "Einstein was born in Germany in 1879 and won two Nobel Prizes."
- Claims: born in Germany (supported), born 1879 (supported), won two Nobel Prizes (not supported). **Faithfulness = 2/3 = 0.67**

Low faithfulness means the LLM is ignoring the context or using its own knowledge. Fix with a stricter prompt, lower temperature, or a better model.
Note: it checks consistency with the **context**, not real-world truth.

---

## 2. Answer Relevancy (generation: does it address the question?)

**Does the answer actually answer the question?** It penalizes incomplete, redundant, or off-topic answers. It does **not** check correctness.

**How it's computed (RAGAS):**
1. LLM generates N artificial questions from the answer
2. Embed them and the original question
3. Take the mean cosine similarity

$$
\text{AnswerRelevancy} = \frac{1}{N}\sum_{i=1}^{N}\cos(E_{q_i}, E_{q})
$$

If the answer is on-topic, the questions generated from it resemble the original, giving a high score. A rambling or evasive answer gives a low score.
Note: a *wrong but on-topic* answer can still score high, so pair it with faithfulness and correctness.

---

## 3. Context Precision (retrieval: is the signal ranked high?)

**Are the relevant chunks ranked at the top, and how little noise is there?** It is rank-aware.

$$
\text{Context Precision@K}=\frac{\sum_{k=1}^{K}\left(\text{Precision@}k \times v_k\right)}{\#\text{relevant items in top }K}
$$

where `v_k = 1` if the chunk at rank k is relevant, else 0.

**Example (K=3), relevance = [1, 0, 1]**
- Precision@1 = 1/1 = 1.0 (relevant)
- Precision@3 = 2/3 = 0.67 (relevant)
- Score = (1.0 + 0.67) / 2 = **0.83**

Same chunks in the order [0, 1, 1] score lower, so **ranking matters**.
Low score means noisy retrieval. Fix with reranking, better embeddings, smaller K, or metadata filters.

---

## 4. Context Recall (retrieval: did we get everything needed?)

**Does the retrieved context contain all the information required to produce the ground-truth answer?**

$$
\text{Context Recall}=\frac{\#\text{ground-truth claims attributable to retrieved context}}{\#\text{claims in ground truth}}
$$

**Example**
- Ground truth: "Paris is the capital of France. It hosted the 2024 Olympics."
- Context only mentions the capital -> **recall = 1/2 = 0.5**

Low score means missing information. Fix with larger K, hybrid search, multi-query, better chunking, or query rewriting.
Requires ground truth.

---

## 5. Retrieval Recall@K (classic IR metric)

**Of all truly relevant documents, what fraction appears in the top K?** Computed from labeled relevance judgments, with no LLM needed.

$$
\text{Recall@K}=\frac{|\text{relevant docs in top }K|}{|\text{all relevant docs}|}
$$

**Example:** 4 relevant chunks exist, 3 are in the top 5, so Recall@5 = 3/4 = **0.75**.

```python
def recall_at_k(retrieved_ids, relevant_ids, k):
    return len(set(retrieved_ids[:k]) & set(relevant_ids)) / len(relevant_ids)

def precision_at_k(retrieved_ids, relevant_ids, k):
    return len(set(retrieved_ids[:k]) & set(relevant_ids)) / k

def mrr(retrieved_ids, relevant_ids):
    for rank, d in enumerate(retrieved_ids, 1):
        if d in relevant_ids:
            return 1 / rank
    return 0.0
```

**Related metrics**

| Metric | Meaning |
|---|---|
| **Hit Rate@K** | Was at least one relevant doc in the top K? |
| **MRR** | Mean of 1/rank of the first relevant result |
| **Precision@K** | Fraction of the top K that is relevant |
| **nDCG@K** | Rank-aware, graded relevance, discounts lower ranks |

**Recall@K vs Context Recall:** Recall@K uses labeled **document IDs** (cheap, deterministic). Context Recall uses **LLM judgment against the ground-truth answer** (semantic, no doc labels needed).

---

## 6. RAGAS

**RAGAS** (Retrieval-Augmented Generation Assessment) is an open-source framework (Es et al., 2023) for **reference-light, LLM-as-judge** RAG evaluation. Its core metrics are the four above (faithfulness, answer relevancy, context precision, context recall).

```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from datasets import Dataset

data = {
    "question": ["What is the leave policy?"],
    "answer": ["Employees get 20 paid leaves per year."],
    "contexts": [["Employees are entitled to 20 paid leaves annually.", "..."]],
    "ground_truth": ["20 paid leaves per year."],
}

result = evaluate(
    Dataset.from_dict(data),
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
)
print(result)   # per-metric scores 0-1
```

> The RAGAS API and column names have changed across versions (newer versions use `user_input`, `response`, `retrieved_contexts`, `reference`). Check the docs for the version you install.

**Strengths:** fast, automated, no need to hand-label everything, can generate a synthetic test set from your documents.
**Limitations:** an LLM judge has bias, variance, and cost. Scores are relative (use them to compare versions, not as absolute truth). Validate against human labels on a sample.

**Alternatives:** TruLens, DeepEval, LangSmith, Arize Phoenix, ARES.

---

## Metric to symptom to fix

| Low metric | Meaning | Fix |
|---|---|---|
| Context Recall / Recall@K | Retriever misses needed info | Hybrid search, multi-query, higher K, better chunking and embeddings |
| Context Precision | Too much noise, relevant chunks ranked low | Reranker, smaller K, metadata filter, compression |
| Faithfulness | LLM hallucinating beyond context | Stricter prompt, lower temperature, citation requirement |
| Answer Relevancy | Off-topic or evasive answer | Better prompt, query rewriting, check retrieval |
| Good retrieval and generation scores but bad user feedback | Dataset or metric mismatch | Improve the eval set, add human review |

**Diagnosis flow**
```
Bad answer?
 |- Context Recall low?    -> retrieval is missing info
 |- Context Precision low? -> retrieval is noisy
 |- Both fine, Faithfulness low? -> generator problem
 `- Faithfulness fine, Relevancy low? -> prompt / question-understanding problem
```

---

## Building an evaluation process

1. **Golden dataset**: 50-200+ real questions with ground-truth answers and relevant doc IDs, covering easy, hard, multi-hop, and unanswerable cases
2. **Synthetic data**: generate Q&A from your docs (RAGAS TestsetGenerator), then have a human review it
3. **Component-level evals**: retrieval metrics (Recall@K, MRR, nDCG) separately from generation metrics
4. **LLM-as-judge**: use a strong model with clear rubrics. Watch for self-preference and position bias.
5. **Human spot-checks**: calibrate the automatic metrics
6. **Regression testing in CI**: run evals on every change (chunk size, embedding model, prompt) and track scores over time
7. **Online monitoring**: thumbs up/down, citation click-through, escalation rate, latency, cost
8. **Change one variable at a time**

---

## Interview Q&A

**Q: How do you evaluate a RAG system?**
Evaluate retrieval and generation separately. Retrieval: Recall@K, MRR, nDCG, context precision and recall. Generation: faithfulness and answer relevancy, plus correctness against ground truth. Use a golden dataset, automate with RAGAS or similar, validate against human judgment, and run it in CI to catch regressions.

**Q: Faithfulness vs answer relevancy?**
Faithfulness asks "is the answer supported by the retrieved context?" (hallucination). Answer relevancy asks "does the answer address the question?" An answer can be faithful but irrelevant, or relevant but unfaithful.

**Q: Context precision vs context recall?**
Precision measures noise (are the retrieved chunks relevant, and ranked high?). Recall measures completeness (did we retrieve everything needed?). Increasing K usually raises recall and lowers precision. Rerankers raise precision.

**Q: Context Recall vs Recall@K?**
Recall@K is a classic IR metric based on labeled relevant document IDs. Context Recall (RAGAS) uses an LLM to check whether each claim of the ground-truth answer is supported by the retrieved context, so it needs no chunk-level labels.

**Q: How is answer relevancy computed in RAGAS?**
The LLM generates several questions from the answer. We compute the cosine similarity between each generated question's embedding and the original question's, then average.

**Q: Limitations of LLM-as-judge metrics?**
Non-determinism, judge bias (length, position, self-preference), cost, and sensitivity to prompts. Mitigate with a strong judge model, temperature 0, clear rubrics, multiple runs, and human calibration.

**Q: Retrieval is great but answers are bad. What do you check?**
Check the prompt, context ordering (lost in the middle), context length, the model's instruction-following, and faithfulness. Look at whether the context is cluttered and whether the answer needs reasoning the model can't do.

**Q: Answers are good but sometimes wrong in production. Why?**
The eval set doesn't represent real queries, the index is stale, ground truth is outdated, or there is distribution shift. Add production queries and feedback to the eval set.

**Q: How would you build an eval set with no labels?**
Generate synthetic questions from document chunks with an LLM (including multi-hop and adversarial ones), filter for quality, and have humans review a sample. Add real user queries as they arrive.

**Q: Which metric would you track first?**
Recall@K first, because if the answer isn't retrieved, nothing downstream can fix it. Then faithfulness for trust.

## Related topics

[Basic RAG](../basic-rag) | [Advanced RAG](../advanced-rag)
