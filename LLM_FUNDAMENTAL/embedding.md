# Embeddings: Dense Vector Representations

An embedding maps a token, sentence, or document to a **dense vector of floats** such that semantically similar items are close together in vector space.

```
"king"  -> [0.21, -0.43, 0.88, ...]   (e.g. 768 dims)
"queen" -> [0.19, -0.40, 0.91, ...]   close to king
"apple" -> [-0.7, 0.12, -0.3, ...]    far from king
```

## Two kinds

1. **Token embeddings** are the learned lookup table inside an LLM (`vocab_size x d_model`). Token ID -> vector.
2. **Text embeddings** are produced by dedicated models for whole sentences or documents (used in search and RAG).

## Similarity

```python
import numpy as np

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
```

## Example: sentence embeddings

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
vecs = model.encode(["I love pizza", "Pizza is my favorite food", "The stock market fell"])
# vecs[0] and vecs[1] will be much more similar than vecs[0] and vecs[2]
```

## Use cases

- Semantic search and **RAG** (store vectors in FAISS, Chroma, Pinecone, pgvector, etc.)
- Clustering and classification
- Recommendation
- Deduplication

## Notes

- Contextual embeddings (Transformer outputs) change with the surrounding words. Static ones (Word2Vec, GloVe) don't.
- Always use the **same model** for indexing and querying.
- Higher dimensions are not always better, so benchmark on your own data.

## Related topics

[Tokenization](../tokenization) | [Transformer](../transformer)
