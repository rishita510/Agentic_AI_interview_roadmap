# LangChain

LangChain is a framework for building LLM applications. It gives you **standard interfaces** (models, prompts, tools, retrievers, parsers) and a way to **compose** them into pipelines. Its core abstraction is the **Runnable**.

```
Prompt Template -> Model -> Output Parser          (a chain)
Query -> Retriever -> Prompt -> Model -> Parser    (a RAG chain)
```

## Ecosystem

| Package | Purpose |
|---|---|
| `langchain-core` | Base abstractions: Runnables, prompts, messages, parsers, tools |
| `langchain` | High-level agents (`create_agent`), `init_chat_model` |
| `langchain-openai`, `langchain-anthropic`, ... | Provider integrations |
| `langchain-community` | Third-party integrations (loaders, vector stores) |
| `langgraph` | Stateful, controllable agent and workflow orchestration |
| `langsmith` | Tracing, evaluation, monitoring |

> **Version note (v1+):** old classes such as `LLMChain`, `ConversationalRetrievalChain`, and `AgentExecutor` are legacy (moved to `langchain-classic`). The modern approach is **LCEL for simple chains, LangGraph / `create_agent` for agents**. Know this for interviews.

```python
from langchain.chat_models import init_chat_model
llm = init_chat_model("gpt-4o-mini", model_provider="openai", temperature=0)
# or: from langchain_openai import ChatOpenAI; llm = ChatOpenAI(model="gpt-4o-mini")
```

## Messages

Chat models take and return **messages**: `SystemMessage`, `HumanMessage`, `AIMessage` (may carry `tool_calls`), `ToolMessage`.

---

## 1. Prompt Templates

A prompt template turns **input variables into a prompt**, so prompts are reusable and parameterized.

```python
from langchain_core.prompts import (
    PromptTemplate, ChatPromptTemplate, MessagesPlaceholder
)

# String template (for completion-style use)
pt = PromptTemplate.from_template("Explain {topic} in one line.")
pt.invoke({"topic": "RAG"})

# Chat template (most common)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}. Be concise."),
    MessagesPlaceholder("history", optional=True),   # inject chat history
    ("human", "{question}"),
])
prompt.invoke({"role": "tutor", "question": "What is LCEL?", "history": []})
```

**Useful features**
- `MessagesPlaceholder`: inserts a list of messages (chat history, agent scratchpad)
- `.partial(role="tutor")`: pre-fill some variables
- **Few-shot**: `FewShotChatMessagePromptTemplate` (add examples), optionally with an example selector (semantic similarity or length-based)
- A prompt is a **Runnable**: `prompt.invoke(dict) -> PromptValue` (convertible to messages or string)
- Missing variables raise an error, which catches bugs early

---

## 2. Runnable Interface

Everything in LangChain (prompts, models, parsers, retrievers, tools, graphs) implements **`Runnable`**, so they share one interface.

| Method | Meaning |
|---|---|
| `invoke(input)` | Single input -> single output |
| `batch([inputs])` | Many inputs in parallel |
| `stream(input)` | Yield output chunks as generated |
| `ainvoke / abatch / astream` | Async versions |
| `astream_events(input)` | Stream fine-grained events (tokens, tool starts, retriever results) |

**Key Runnable building blocks**

| Class | Purpose |
|---|---|
| `RunnableLambda(fn)` | Wrap any Python function |
| `RunnablePassthrough` | Pass input through unchanged (or `.assign(new_key=...)` to add keys) |
| `RunnableParallel({...})` | Run several runnables on the same input, return a dict |
| `RunnableBranch` | If/else routing (or just return a runnable from a `RunnableLambda`) |
| `RunnableWithMessageHistory` | Add chat history to a runnable (in v1, prefer LangGraph checkpointers for memory) |

**Configuration methods (return a new runnable)**
```python
chain.with_retry(stop_after_attempt=3)
chain.with_fallbacks([backup_chain])
chain.bind(stop=["\n"])                 # bind constant kwargs
chain.with_config(run_name="my_chain", tags=["prod"], callbacks=[...])
chain.invoke(x, config={"max_concurrency": 5, "configurable": {...}})
```

---

## 3. LCEL (LangChain Expression Language)

LCEL is the **declarative way to compose runnables with the `|` pipe operator**.

```python
from langchain_core.output_parsers import StrOutputParser

chain = prompt | llm | StrOutputParser()
chain.invoke({"role": "tutor", "question": "What is LCEL?"})
```

`a | b` creates a `RunnableSequence`. A **dict** in a chain is auto-converted to a `RunnableParallel`.

**RAG chain with LCEL**
```python
from langchain_core.runnables import RunnablePassthrough

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

rag_prompt = ChatPromptTemplate.from_template(
    "Answer ONLY from the context.\n\nContext:\n{context}\n\nQuestion: {question}"
)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)
rag_chain.invoke("What is BM25?")
```

**Parallel + assign**
```python
from langchain_core.runnables import RunnableParallel

both = RunnableParallel(summary=summ_chain, keywords=kw_chain)
chain = RunnablePassthrough.assign(answer=rag_chain)   # keeps input keys, adds "answer"
```

**Why LCEL?**
- **Streaming** works out of the box (including through parsers)
- **Async and batch** for free
- **Parallelism** automatically for `RunnableParallel`
- **Retries, fallbacks, config** uniformly
- **Tracing** in LangSmith, with every step visible
- Standard interface means components are swappable

**When NOT to use LCEL:** complex control flow (loops, branching, state, human approval). Use **LangGraph** there. LCEL is best for linear or simple DAG pipelines.

---

## 4. Output Parsers

Parsers convert the model's raw output into a usable type.

| Parser | Output |
|---|---|
| `StrOutputParser` | Plain string (`AIMessage.content`) |
| `JsonOutputParser` | Python dict (can stream partial JSON) |
| `PydanticOutputParser` | Validated Pydantic object |
| `CommaSeparatedListOutputParser` | `list[str]` |
| `XMLOutputParser` | Parsed XML |

```python
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

class Person(BaseModel):
    name: str
    age: int = Field(description="Age in years")

parser = PydanticOutputParser(pydantic_object=Person)
prompt = ChatPromptTemplate.from_template(
    "Extract the person.\n{format_instructions}\n\nText: {text}"
).partial(format_instructions=parser.get_format_instructions())

chain = prompt | llm | parser
chain.invoke({"text": "Asha is 29."})   # Person(name='Asha', age=29)
```

**Key points**
- Parsers rely on **prompting the model to follow a format**, so they can fail on malformed output. Handle with retries or fixing parsers (`OutputFixingParser`, `RetryOutputParser`) or `.with_retry()`.
- For reliable typed output, **prefer native structured output / tool calling** (section 6), which uses the provider's API features instead of "please output JSON".
- Parsers are Runnables and support streaming when the type allows.

---

## 5. Tool Calling

The model does **not run tools**. It outputs a structured request (**tool name + arguments**), and **your code executes it** and returns the result.

```
User -> LLM -> AIMessage(tool_calls=[{name, args, id}])
           -> you run the tool -> ToolMessage(content, tool_call_id)
           -> LLM -> final answer
```

**Define tools**
```python
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""     # docstring = description the LLM sees!
    return f"Sunny in {city}"

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b
```
The **name, docstring, and type hints** become the schema the model sees, so write clear descriptions. For richer schemas use `@tool(args_schema=PydanticModel)`.

**Bind and call**
```python
from langchain_core.messages import HumanMessage, ToolMessage

llm_with_tools = llm.bind_tools([get_weather, add])
messages = [HumanMessage("What's the weather in Patna and what is 2+3?")]

ai = llm_with_tools.invoke(messages)
print(ai.tool_calls)   # [{'name': 'get_weather', 'args': {'city': 'Patna'}, 'id': '...'}, ...]

messages.append(ai)
tools = {"get_weather": get_weather, "add": add}
for tc in ai.tool_calls:
    result = tools[tc["name"]].invoke(tc["args"])
    messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

final = llm_with_tools.invoke(messages)
```

**Agent shortcut (v1)**
```python
from langchain.agents import create_agent

agent = create_agent(model="gpt-4o-mini", tools=[get_weather, add],
                     system_prompt="You are a helpful assistant.")
agent.invoke({"messages": [{"role": "user", "content": "Weather in Delhi?"}]})
```
`create_agent` is built on **LangGraph** (a loop of model -> tools -> model until no more tool calls).

**Notes**
- `tool_choice` can force a specific tool or "any tool"
- Models can return **multiple parallel tool calls** in one turn
- Always return a `ToolMessage` with the matching `tool_call_id`
- Handle tool errors gracefully (return the error text so the model can recover)
- Security: validate arguments, restrict permissions, and beware of **prompt injection** via tool outputs

---

## 6. Structured Output

Get **schema-validated typed output** from the model.

```python
from pydantic import BaseModel, Field
from typing import Literal

class Review(BaseModel):
    """Structured movie review analysis."""
    sentiment: Literal["positive", "negative", "neutral"]
    score: int = Field(ge=1, le=10, description="Rating 1-10")
    reasons: list[str]

structured_llm = llm.with_structured_output(Review)
result = structured_llm.invoke("The movie was thrilling but the ending dragged.")
# Review(sentiment='positive', score=7, reasons=[...])
```

**How it works under the hood:** the schema is sent to the provider using the best available mechanism (native **JSON-schema / structured outputs mode**, or **tool calling**), and the result is parsed and validated.

| Option | Detail |
|---|---|
| Schema types | Pydantic model (validated object), `TypedDict`, or JSON Schema dict (returns dict) |
| `method=` | `"json_schema"`, `"function_calling"`, `"json_mode"` (provider-dependent) |
| `include_raw=True` | Returns `{"raw": AIMessage, "parsed": ..., "parsing_error": ...}` |

**Structured output vs output parsers vs tool calling**

| | Reliability | Notes |
|---|---|---|
| Prompt + parser | Lowest | Works with any model, can break |
| Tool calling / function calling | High | Needs a tool-capable model |
| Native JSON-schema mode | Highest | Provider-enforced schema |

Agents can also return structured data: `create_agent(..., response_format=Schema)`.

---

## 7. Retrievers

A retriever takes a **string query and returns `list[Document]`**. It is a **Runnable** (`retriever.invoke("query")`), and it is more general than a vector store because it only needs to *return documents* (it could be search, SQL, a graph, or an API).

`Document` = `page_content: str` + `metadata: dict`.

```python
vectorstore = Chroma.from_documents(chunks, embedding)       # any vector store
retriever = vectorstore.as_retriever(
    search_type="mmr",                                       # "similarity" | "mmr" | "similarity_score_threshold"
    search_kwargs={"k": 5, "fetch_k": 20, "filter": {"year": 2025}},
)
docs = retriever.invoke("What is the leave policy?")
```

**Built-in advanced retrievers**

| Retriever | Idea |
|---|---|
| `MultiQueryRetriever` | LLM generates query variants, merges results |
| `ParentDocumentRetriever` | Search small chunks, return the larger parent |
| `EnsembleRetriever` | Combine retrievers (e.g., BM25 + vector) with RRF |
| `ContextualCompressionRetriever` | Wrap a retriever with a compressor/reranker |
| `SelfQueryRetriever` | LLM turns the query into query + metadata filter |
| `BM25Retriever` | Keyword retrieval |

```python
from langchain.retrievers import EnsembleRetriever
hybrid = EnsembleRetriever(retrievers=[bm25_retriever, vec_retriever], weights=[0.4, 0.6])
```
(Import paths for some of these have moved between `langchain`, `langchain-classic`, and `langchain-community` across versions, so check the docs for the version you use.)

**Custom retriever**
```python
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document

class MyRetriever(BaseRetriever):
    def _get_relevant_documents(self, query, *, run_manager):
        return [Document(page_content="...", metadata={"source": "x"})]
```

**Retriever as a tool (agentic RAG):** wrap it with `@tool` (or `create_retriever_tool`) so the agent decides *when* to retrieve.

---

## 8. Callbacks

Callbacks let you **hook into events** during execution for logging, tracing, streaming, metrics, and cost tracking.

**Events:** `on_llm_start`, `on_chat_model_start`, `on_llm_new_token`, `on_llm_end`, `on_llm_error`, `on_chain_start/end/error`, `on_tool_start/end/error`, `on_retriever_start/end`.

```python
from langchain_core.callbacks import BaseCallbackHandler
import time

class TimingHandler(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        self.t0 = time.time()
    def on_llm_new_token(self, token, **kwargs):
        print(token, end="", flush=True)           # live streaming
    def on_llm_end(self, response, **kwargs):
        print(f"\n[{time.time()-self.t0:.2f}s]")
    def on_tool_start(self, serialized, input_str, **kwargs):
        print("TOOL:", serialized.get("name"), input_str)

chain.invoke(inputs, config={"callbacks": [TimingHandler()]})
```

**Request-time vs constructor callbacks**
- Passed in `config={"callbacks": [...]}` at invoke time, they apply to that run **and all child runs** (propagate).
- Passed in a component's constructor (`ChatOpenAI(callbacks=[...])`), they apply **only to that object**.

**Other facts**
- `AsyncCallbackHandler` for async code
- **LangSmith tracing** is built on this system (enable with env vars `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY=...`)
- `get_openai_callback()` (OpenAI) tracks tokens and cost
- For most monitoring needs, **LangSmith** or OpenTelemetry replaces hand-written handlers

---

## Interview Q&A

**Q: What is LangChain and why use it?**
A framework providing standard interfaces (models, prompts, tools, retrievers, parsers) and composition tools. Benefits: provider-agnostic code, fast prototyping, built-in streaming/async/batching, tracing via LangSmith. Trade-offs: abstractions can hide behavior and APIs change quickly, so many teams use thin wrappers or the raw SDK for simple cases.

**Q: What is a Runnable?**
The universal interface (`invoke`, `batch`, `stream`, async variants) implemented by prompts, models, parsers, retrievers, tools, and compiled graphs. It makes components composable and interchangeable.

**Q: What is LCEL and how does `|` work?**
A declarative composition syntax. `a | b` builds a `RunnableSequence` where a's output feeds b's input. Dicts become `RunnableParallel`. It gives streaming, async, batching, parallelism, and tracing automatically.

**Q: LCEL vs LangGraph?**
LCEL is for linear or DAG pipelines. LangGraph is for **stateful, cyclic** workflows with branching, loops, persistence, human-in-the-loop, and multi-agent control. Use LCEL for "prompt -> model -> parser" and RAG chains, LangGraph for agents.

**Q: Output parser vs `with_structured_output`?**
Parsers post-process free text (format instructions in the prompt, can fail). `with_structured_output` uses the provider's native schema or tool-calling features, so it is more reliable. Prefer it when the model supports it.

**Q: How does tool calling work? Does the LLM execute the tool?**
No. The model emits `tool_calls` (name + JSON args). The application executes the tool and sends the result back as a `ToolMessage` with the same `tool_call_id`. The loop continues until the model returns a normal answer. `create_agent` or LangGraph automates the loop.

**Q: How does `@tool` know the tool schema?**
From the function name, type hints, and docstring (or an explicit `args_schema`). That is why good docstrings matter.

**Q: Retriever vs vector store?**
A vector store stores and searches embeddings. A retriever is an interface (`query -> docs`) that can wrap a vector store, BM25, SQL, an API, or an ensemble. `vectorstore.as_retriever()` bridges them.

**Q: How do you add chat memory?**
Legacy: `RunnableWithMessageHistory`. Modern: **LangGraph checkpointer** with a `thread_id` (short-term memory) plus a **Store** for long-term memory. Also trim or summarize history to fit the context window.

**Q: How do you debug a LangChain app?**
Enable LangSmith tracing to see every step's input, output, latency, and token use. Use `astream_events` or callbacks for custom logging, and set `verbose` or debug mode locally.

**Q: How do you make a chain robust?**
`.with_retry()`, `.with_fallbacks()`, timeouts, validate structured output, handle tool errors, and set `max_concurrency` for batches.

**Q: Difference between `invoke`, `stream`, `batch`?**
`invoke` returns one full result, `stream` yields chunks as they are produced, and `batch` processes a list of inputs concurrently.

**Q: What are callbacks used for?**
Logging, tracing, token streaming, metrics, and cost tracking by hooking into lifecycle events. Runtime callbacks propagate to child runs, while constructor callbacks do not.

**Q: Design question: build a RAG chatbot with LangChain.**
Load and chunk documents, embed into a vector store, build a retriever (hybrid plus rerank), write a RAG prompt with `MessagesPlaceholder` for history, compose with LCEL, add a query-rewriting step for follow-ups, use `with_structured_output` if you need citations, trace with LangSmith, and evaluate with RAGAS. Move to LangGraph if you need loops, fallbacks, or approvals.

## Related topics

[LangGraph](../langgraph) | RAG: Basic, Advanced, Evaluation
