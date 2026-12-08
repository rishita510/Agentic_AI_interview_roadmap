# Basic RAG

**Retrieval-Augmented Generation (RAG)** gives an LLM relevant external knowledge at query time, so answers are grounded in your data instead of only the model's memory.

**Why RAG?**
- Reduces hallucination (grounds answers in sources)
- Gives access to private and fresh data (no retraining)
- Allows citations
- Cheaper and easier to update than fine-tuning

## Pipeline

```
OFFLINE (indexing)
Documents -> Ingestion -> Chunking -> Embedding -> Vector DB

ONLINE (query time)
Query -> Embed -> Similarity search (Top-K) -> Context construction
      -> Prompt + LLM -> Answer (+ citations)
```

---

## 1. Document Ingestion

Load raw data from many sources and convert it to clean text plus **metadata**.

| Source | Tools |
|---|---|
| PDF | PyMuPDF, pdfplumber, Unstructured |
| Scanned PDF / images | OCR (Tesseract, Textract) |
| Web pages | BeautifulSoup, Trafilatura |
| Office files | python-docx, Unstructured |
| DBs / APIs / Notion / Drive | LlamaIndex or LangChain loaders |

**Do:**
- Remove boilerplate (headers, footers, nav bars, page numbers)
- Preserve structure (headings, tables, lists)
- Attach metadata: `source`, `page`, `section`, `date`, `author`, `doc_type`
- Deduplicate documents
- Handle tables separately (convert to markdown or text rows)

> Garbage in, garbage out. Bad parsing is the #1 hidden cause of bad RAG.

---

## 2. Chunking Strategies

Documents are split into chunks because embeddings and LLM context are limited, and smaller chunks give more precise retrieval.

| Strategy | How | Pros | Cons |
|---|---|---|---|
| **Fixed-size** | Every N tokens/chars | Simple, fast | Cuts mid-sentence |
| **Recursive character** | Split on `\n\n`, `\n`, `. `, ` ` in order until size fits | Good default | Ignores meaning |
| **Sentence-based** | Group sentences | Clean boundaries | Uneven sizes |
| **Semantic** | Split where embedding similarity between sentences drops | Topic-coherent | Slower, costlier |
| **Structure-aware** | Split by headings, sections, markdown, code blocks | Preserves context | Needs structured input |
| **Sliding window** | Overlapping windows | Keeps boundary context | Redundancy |
| **Parent-child** | Small chunks for search, big chunks for LLM | Precision plus context | More complex (see Advanced RAG) |

**Rules of thumb**
- Chunk size: **~256-1024 tokens** (start at ~512)
- Overlap: **10-20%** (e.g., 50-100 tokens)
- Too small -> loses context. Too big -> noisy embeddings, wasted prompt budget.
- Match the chunk size to the **embedding model's max input** and to the question type (facts need small chunks, summaries need large ones).
- **Always tune chunking on your own eval set.**

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800, chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""],
)
chunks = splitter.split_documents(docs)
```

---

## 3. Embedding Models

Convert text into dense vectors where similar meaning means a close vector.

| Model | Notes |
|---|---|
| OpenAI `text-embedding-3-small/large` | Hosted, strong, supports dimension truncation |
| Cohere `embed-v3` | Hosted, multilingual |
| `bge-base/large`, `e5`, `gte` | Strong open-source |
| `all-MiniLM-L6-v2` | Small, fast, good baseline |

**How to choose:** check the **MTEB leaderboard**, but validate on *your* data. Consider dimensions, max tokens, language, latency, cost, and hosted vs local.

**Important details**
- Use the **same model** for documents and queries.
- Some models need prefixes (e.g., E5: `"query: ..."` / `"passage: ..."`).
- Normalize vectors if you use cosine or dot product.
- **Bi-encoder**: query and doc are embedded independently (fast, indexable). This is what retrieval uses.
- Changing the embedding model means **re-indexing everything**.

---

## 4. Vector Databases

Store vectors plus metadata and support fast **approximate nearest neighbor (ANN)** search.

| DB | Type | Notes |
|---|---|---|
| FAISS | Library | Fast, in-memory, no metadata layer |
| Chroma | Embedded DB | Easy for prototypes |
| Qdrant / Weaviate / Milvus | Dedicated | Rich filtering, scalable |
| Pinecone | Managed | Serverless, low ops |
| pgvector | Postgres extension | Use SQL + vectors together |

**ANN index types**
- **Flat**: exact brute force, 100% recall, slow at scale
- **HNSW**: graph-based, high recall and speed, high memory (most popular)
- **IVF**: clusters vectors, searches the nearest clusters
- **PQ (Product Quantization)**: compresses vectors, saves memory, loses some accuracy

**Trade-off:** recall vs latency vs memory.

---

## 5. Similarity Search

| Metric | Formula idea | Notes |
|---|---|---|
| **Cosine similarity** | angle between vectors | Most common for text |
| **Dot product** | `a . b` | Same as cosine if normalized, faster |
| **Euclidean (L2)** | straight-line distance | Lower is closer |

$$
\cos(a,b) = \frac{a \cdot b}{\|a\|\,\|b\|}
$$

- **Exact (kNN)** gives perfect results but is O(N).
- **Approximate (ANN)** is much faster with a tiny recall loss.

---

## 6. Top-K Retrieval

Return the `K` most similar chunks.

- Typical **K = 3-10**
- Too low -> miss the answer (low recall)
- Too high -> noise, higher cost, "lost in the middle"
- Common pattern: retrieve **more** (K=20-50), then **rerank** down to 3-5 (see Advanced RAG)
- Can add a **similarity score threshold** to drop weak matches (this also lets the system say "I don't know")
- **MMR (Maximal Marginal Relevance)** improves diversity by reducing near-duplicate chunks

---

## 7. Context Construction

Turn the retrieved chunks into the prompt context.

- Respect the **token budget**: `prompt + context + output <= context window`
- Remove duplicates, merge adjacent chunks from the same doc
- Order matters. LLMs attend best to the **start and end** (lost-in-the-middle), so put the best chunks first or last.
- Label each chunk with `[source, page]` so the model can **cite**
- Separate context clearly from instructions (delimiters or XML tags)

```text
[1] (handbook.pdf, p.4) Employees get 20 paid leaves per year...
[2] (policy.pdf, p.2) Unused leaves carry over up to 5 days...
```

---

## 8. Generation

The LLM answers **using only the context**.

```text
You are a helpful assistant. Answer ONLY using the context below.
If the answer is not in the context, say "I don't know."
Cite sources as [1], [2].

Context:
{context}

Question: {question}
Answer:
```

**Tips**
- Low temperature (0-0.3) for factual answers
- Require citations
- Instruct explicit refusal when the context is insufficient
- Stream the output for better UX

---

## Minimal end-to-end code

```python
import faiss, numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI

emb = SentenceTransformer("all-MiniLM-L6-v2")
client = OpenAI()

# --- Indexing ---
chunks = ["RAG grounds LLMs in external data.", "BM25 is a keyword ranking function.", "..."]
vecs = emb.encode(chunks, normalize_embeddings=True)
index = faiss.IndexFlatIP(vecs.shape[1])      # inner product = cosine (normalized)
index.add(np.array(vecs, dtype="float32"))

# --- Query ---
def rag(question, k=3):
    q = emb.encode([question], normalize_embeddings=True)
    scores, ids = index.search(np.array(q, dtype="float32"), k)
    context = "\n".join(f"[{i+1}] {chunks[j]}" for i, j in enumerate(ids[0]))
    prompt = f"Answer ONLY from the context. Say 'I don't know' if missing.\n\nContext:\n{context}\n\nQuestion: {question}"
    resp = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content

print(rag("What is BM25?"))
```

---

## Common failure modes

| Symptom | Likely cause | Fix |
|---|---|---|
| Answer exists but isn't found | Bad chunking, weak embeddings, K too low | Tune chunks, better model, hybrid search |
| Retrieved chunks are irrelevant | Query/doc mismatch | Query rewriting, reranking |
| Correct chunk but wrong answer | Prompt or LLM issue, lost in the middle | Better prompt, reorder context |
| Hallucination despite RAG | Weak grounding instruction | Force citations and refusal |
| Stale answers | Index not updated | Incremental re-indexing |

---

## Interview Q&A

**Q: What is RAG and why use it over fine-tuning?**
RAG retrieves external knowledge at inference time and feeds it to the LLM. It is better for fresh, private, or frequently changing knowledge, supports citations, and is cheaper to update. Fine-tuning is better for changing *style, format, or behavior*, not for injecting facts. They can be combined.

**Q: How do you choose chunk size?**
It depends on the document type and the question type. Start at ~512 tokens with 10-20% overlap, then run experiments on an eval set and measure retrieval recall and answer quality. Small chunks give precision, large ones give context.

**Q: Cosine vs dot product vs L2?**
Cosine measures direction and ignores magnitude. With normalized vectors, cosine equals dot product, and dot product is faster. L2 is a distance measure. Use whichever the embedding model was trained for.

**Q: What is HNSW?**
Hierarchical Navigable Small World, a multi-layer graph index. Search starts at a sparse top layer and greedily moves to the nearest neighbors, descending to denser layers. It gives high recall and low latency at the cost of memory.

**Q: Your RAG gives wrong answers. How do you debug?**
Split the problem: (1) Was the right chunk retrieved? If not, fix ingestion, chunking, embeddings, or K, and use hybrid search or reranking. (2) If it was retrieved, was it in the prompt and placed well? (3) If it was in the prompt, is the generator ignoring it? Fix the prompt and grounding. Measure each stage separately (see Evaluation).

**Q: How do you handle "I don't know" cases?**
Use a similarity threshold, instruct the model to refuse when the context is insufficient, and measure with faithfulness checks.

**Q: How do you update the index when documents change?**
Use document IDs and content hashes, then upsert or delete only the changed chunks (incremental indexing) instead of rebuilding everything.

**Q: Why retrieve K=20 and then rerank to 5?**
Bi-encoder retrieval is fast but coarse. A cross-encoder reranker is slower but more accurate, so you apply it only to the small candidate set.

## Related topics

[Advanced RAG](../advanced-rag) | [Evaluation](../evaluation)
