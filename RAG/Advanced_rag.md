# Advanced RAG

Basic RAG (embed -> top-K -> generate) breaks on real data. Advanced RAG improves each stage: **before retrieval**, **during retrieval**, and **after retrieval**.

```
PRE-RETRIEVAL         RETRIEVAL               POST-RETRIEVAL
Query rewriting       Hybrid search (BM25+    Reranking
Multi-query           dense), metadata        Contextual compression
HyDE, decomposition   filtering,              Parent-child expansion
                      parent-child index
                      
CONTROL FLOW: Self-RAG | Corrective RAG | Graph RAG
```

---

## 1. Hybrid Search

Combine **keyword (sparse)** and **semantic (dense)** retrieval.

| | Dense (embeddings) | Sparse (BM25) |
|---|---|---|
| Strength | Synonyms, paraphrase, meaning | Exact terms, IDs, names, codes, rare words |
| Weakness | Misses exact keywords (`ERR_4021`) | No semantic understanding |

Run both, then **fuse** the results.

### Reciprocal Rank Fusion (RRF)

Rank-based, needs no score normalization:

$$
RRF(d) = \sum_{r \in rankers} \frac{1}{k + rank_r(d)}, \quad k \approx 60
$$

```python
def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:                 # each = ordered list of doc ids
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

fused = rrf([bm25_ids, dense_ids])
```

Alternative: **weighted score fusion** `alpha * dense + (1-alpha) * bm25`, which requires normalizing the scores first.

---

## 2. BM25

The classic keyword ranking function (an improved TF-IDF).

$$
score(D,Q)=\sum_{q_i \in Q} IDF(q_i)\cdot\frac{f(q_i,D)(k_1+1)}{f(q_i,D)+k_1\left(1-b+b\frac{|D|}{avgdl}\right)}
$$

- **IDF**: rare terms count more
- **TF saturation (k1 ~ 1.2-2.0)**: repeating a word has diminishing returns
- **Length normalization (b ~ 0.75)**: long documents don't win just for being long
- Works on an inverted index, so it is very fast and needs no GPU

```python
from rank_bm25 import BM25Okapi

tokenized = [c.lower().split() for c in chunks]
bm25 = BM25Okapi(tokenized)
scores = bm25.get_scores("error 4021 timeout".lower().split())
top = scores.argsort()[::-1][:10]
```

Production: Elasticsearch/OpenSearch, or Qdrant/Weaviate with native hybrid support.

---

## 3. Reranking

Two-stage retrieval: **retrieve wide, rerank narrow**.

| | Bi-encoder (retrieval) | Cross-encoder (reranker) |
|---|---|---|
| Input | Query and doc encoded **separately** | Query + doc encoded **together** |
| Speed | Fast (precomputed vectors) | Slow (one forward pass per pair) |
| Accuracy | Good | Much better (full token interaction) |
| Use | Stage 1 over millions | Stage 2 over ~20-100 candidates |

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("BAAI/bge-reranker-base")
pairs = [(query, c) for c in candidates]          # e.g. top 50 from hybrid search
scores = reranker.predict(pairs)
top5 = [c for _, c in sorted(zip(scores, candidates), reverse=True)[:5]]
```

Options: Cohere Rerank, bge-reranker, ColBERT (late interaction), LLM-based rerankers.
**Trade-off:** extra latency and cost for a big precision gain. This is often the single highest-ROI upgrade.

---

## 4. Query Rewriting

User queries are often vague, conversational, or lack context. Rewrite them before retrieval.

- **Contextualization**: "What about its price?" -> "What is the price of the Pro plan?" (uses chat history)
- **Expansion / cleanup**: add synonyms, fix typos, expand abbreviations
- **HyDE (Hypothetical Document Embeddings)**: the LLM writes a fake answer, and you embed *that* to search (answers look more like documents than questions do)
- **Step-back prompting**: ask a more general question first to fetch background
- **Decomposition**: split complex questions into sub-questions ("Compare A and B" -> retrieve A, retrieve B)

```text
Given the chat history and the latest question, rewrite the question
so it is standalone and optimized for search. Output only the rewritten query.
```

---

## 5. Multi-Query Retrieval

Generate **several variants** of the query, retrieve for each, then merge (dedupe or RRF).

```
Query -> LLM -> [q1, q2, q3] -> retrieve each -> RRF/union -> candidates
```

- Improves **recall** by covering different phrasings
- Often called **RAG-Fusion** when combined with RRF
- Cost: more LLM calls and more retrievals (higher latency)

---

## 6. Metadata Filtering

Narrow the search space using structured fields (`year`, `department`, `doc_type`, `user_id`, `language`).

```python
results = vectordb.search(
    query_vec, top_k=10,
    filter={"department": "HR", "year": {"$gte": 2024}},
)
```

- **Pre-filtering**: filter first, then ANN search (accurate, but depends on the DB supporting it efficiently)
- **Post-filtering**: ANN first, then filter (may leave too few results)
- **Self-querying retriever**: the LLM converts "HR policies after 2023" into `query + filter`
- Essential for **multi-tenancy and access control** (filter by `user_id` or ACL so users never see others' data)

---

## 7. Parent-Child Retrieval (Small-to-Big)

The tension: small chunks embed precisely, but large chunks give the LLM better context.

**Solution:** index small **child** chunks, but return the larger **parent** chunk (or the section or full doc) to the LLM.

```
Document -> Parent chunks (~2000 tokens)
              -> Child chunks (~200 tokens, embedded and searched)

Search matches child -> look up parent_id -> send PARENT to LLM
```

Variants: **sentence-window retrieval** (match a sentence, return +/- N neighbors), and **auto-merging retrieval** (if most children of a parent are retrieved, return the parent).

---

## 8. Contextual Compression

Retrieved chunks contain irrelevant text. Compress them **after retrieval** so only query-relevant content reaches the LLM.

- **LLM extractor**: "extract only the parts relevant to the question"
- **Embedding filter**: drop sentences below a similarity threshold
- **Reranker-based pruning**: keep only top sentences
- Benefits: less noise, lower token cost, mitigates lost-in-the-middle
- Risk: over-compression loses details, and extra LLM calls add latency

> Do not confuse with **Anthropic's "Contextual Retrieval"**, which *prepends an LLM-generated context blurb to each chunk before embedding* to fix chunks that lose context. That is an indexing-time technique, not compression.

---

## 9. Self-RAG

**Self-Reflective RAG** (Asai et al., 2023). The model is trained to **decide when to retrieve and to critique its own output** using special **reflection tokens**.

| Token | Question |
|---|---|
| `Retrieve` | Do I need to retrieve for this? |
| `ISREL` | Is this passage relevant? |
| `ISSUP` | Is my answer supported by the passage? |
| `ISUSE` | Is the answer useful overall? |

Flow:
```
Need retrieval? -> no: answer directly
                -> yes: retrieve -> generate per passage -> critique (REL/SUP/USE)
                        -> pick the best-scored generation
```

- Adaptive: no pointless retrieval for simple questions
- Self-checks groundedness
- The original method needs a **fine-tuned model**. In practice people approximate it with LLM-as-judge steps in LangGraph or LlamaIndex.

---

## 10. Corrective RAG (CRAG)

Adds a **retrieval evaluator** that grades retrieved documents and corrects the flow if retrieval is poor (Yan et al., 2024).

```
Retrieve -> Evaluator grades relevance
   |- Correct   -> refine (keep relevant strips) -> generate
   |- Incorrect -> discard -> WEB SEARCH -> generate
   |- Ambiguous -> combine refined docs + web search -> generate
```

- Fallback when the knowledge base can't answer (web search or another source)
- **Knowledge refinement**: decompose docs into strips, filter irrelevant strips
- Typically implemented as a **LangGraph** state graph with grade -> conditional edges

---

## 11. Graph RAG

Vector search retrieves **similar chunks** but struggles with **multi-hop** questions ("How are X and Y connected?") and **global** questions ("What are the main themes across the corpus?").

**Microsoft GraphRAG pipeline**
1. LLM extracts **entities and relationships** from chunks
2. Build a **knowledge graph**
3. Detect **communities** (Leiden algorithm)
4. Generate **community summaries** (hierarchical)
5. Query time:
   - **Local search**: entity-centric, traverse the neighborhood plus related chunks
   - **Global search**: map-reduce over community summaries

| Pros | Cons |
|---|---|
| Multi-hop reasoning, explainable relations | Expensive indexing (many LLM calls) |
| Great for global and thematic questions | Harder to update, more complex |
| Captures structure vector search misses | Overkill for simple lookups |

Alternatives: LightRAG, Neo4j + LLM (text-to-Cypher), knowledge graph + vector hybrids.

---

## Putting it together: production pipeline

```
User query
  -> Query rewrite / multi-query / (HyDE)
  -> Metadata filter
  -> Hybrid search (BM25 + dense) -> RRF  (top 50)
  -> Cross-encoder rerank (top 5)
  -> Parent expansion
  -> Contextual compression
  -> LLM generation with citations
  -> (Optional) Self-check / CRAG fallback
```

## When to use what

| Problem | Technique |
|---|---|
| Exact keywords, IDs, codes missed | Hybrid search + BM25 |
| Right doc in top 50 but not top 5 | Reranking |
| Vague or follow-up queries | Query rewriting |
| Low recall, varied phrasing | Multi-query |
| Need to restrict by date, user, type | Metadata filtering |
| Chunks lack surrounding context | Parent-child |
| Too much noise, token cost | Contextual compression |
| Retrieval sometimes fails entirely | Corrective RAG |
| Unneeded retrieval, unsupported answers | Self-RAG |
| Multi-hop and global questions | Graph RAG |

---

## Interview Q&A

**Q: Why hybrid search instead of only vector search?**
Dense retrieval captures meaning but can miss exact tokens such as error codes, product IDs, and names. BM25 nails exact matches but misses paraphrases. Fusing them (RRF) improves recall across both query types.

**Q: Why is RRF popular?**
It uses only ranks, so it needs no score normalization (BM25 and cosine scores are on different scales), it has a single robust parameter (k~60), and it works well without tuning.

**Q: Bi-encoder vs cross-encoder?**
A bi-encoder embeds query and doc separately, so doc vectors can be precomputed (fast, scalable, less accurate). A cross-encoder feeds query and doc together, so attention sees both (slow, accurate). Use the bi-encoder for retrieval and the cross-encoder to rerank the top candidates.

**Q: What does the "b" parameter in BM25 do?**
It controls document length normalization. b=0 means none, b=1 means full normalization.

**Q: What is HyDE and when does it fail?**
The LLM generates a hypothetical answer, and you embed it for retrieval. It helps when queries are short or abstract. It fails when the LLM lacks domain knowledge and hallucinates a misleading answer, which pulls retrieval in the wrong direction.

**Q: Pre-filter vs post-filter in vector search?**
Pre-filtering restricts candidates before ANN search (correct, but harder for some indexes). Post-filtering runs ANN first and then filters, and may return fewer than K results if most hits get filtered out.

**Q: Explain parent-child retrieval.**
Embed small chunks for precise matching, but return their larger parent to the LLM for context. It resolves the precision vs context trade-off.

**Q: Self-RAG vs Corrective RAG?**
Self-RAG trains the model to emit reflection tokens that decide whether to retrieve and critique relevance, support, and usefulness. CRAG adds an external *retrieval evaluator* that grades retrieved documents and triggers corrective actions (refinement or web search). Self-RAG changes the model, while CRAG changes the pipeline.

**Q: When would you choose Graph RAG?**
For multi-hop relational questions and corpus-level summarization, such as investigations, legal and biomedical relationships, or "main themes" questions. I would avoid it for simple factual lookups because of the indexing cost.

**Q: How do you reduce latency in an advanced RAG pipeline?**
Run BM25 and dense search in parallel, limit the reranker to ~20-50 candidates, cache embeddings and frequent queries, use a smaller or faster reranker, stream the output, and apply query rewriting only when needed (e.g., for follow-up questions).

**Q: Order the techniques you'd add to a baseline RAG for the best ROI.**
Fix ingestion and chunking, then add hybrid search, then reranking, then query rewriting, then metadata filters, then parent-child. Add agentic techniques (CRAG, Self-RAG, Graph RAG) last, only where evaluation shows a need.

## Related topics

[Basic RAG](../basic-rag) | [Evaluation](../evaluation)
