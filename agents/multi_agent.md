# Multi-Agent Systems

A **multi-agent system (MAS)** splits one big task across several LLM-powered agents, each with its own role, prompt, tools, and sometimes its own model or memory. The architecture is the answer to one question: **who decides what runs next, and how does information flow?**

> Don't memorize names. For any architecture ask: (1) Who controls the flow? (2) What does each agent see? (3) Where does it break?

---

## 0. Why multi-agent at all?

A single agent with 30 tools and a giant prompt degrades. It picks wrong tools, loses focus, and overflows context. Splitting helps because of:

| Problem in a single agent | How multi-agent helps |
|---|---|
| Too many tools, so wrong tool choice | Each agent gets a **small, focused toolset** |
| One huge prompt, so instructions conflict | Each agent has a **short, specialized prompt** |
| Context window fills with irrelevant history | Each agent sees **only what it needs** (context isolation) |
| Sequential work is slow | Independent agents run **in parallel** |
| One model for everything is costly | **Cheap model** for easy roles, **strong model** for hard ones |
| Hard to test and debug one blob | Test and swap each agent **independently** |

### The honest trade-offs (interviewers love this)

- **More LLM calls means more cost and latency.** Multi-agent runs often use several times more tokens than a single agent.
- **More failure modes**: bad handoffs, lost context, agents talking past each other, infinite loops.
- **Harder debugging.** You need tracing (LangSmith).
- **Don't use it by default.** Start with one agent + tools. Move to multi-agent when you measurably hit tool overload, context bloat, or need parallelism.
- Parallel **read/research** tasks suit multi-agent well. Tightly coupled **write/coding** tasks suit it poorly, because agents make conflicting decisions without shared context.

**Rule of thumb:** *workflow* (fixed path, you control it) beats *agent* (LLM decides) when the steps are known. Use agents only for open-ended parts.

---

## 1. The core idea: three design axes

Every architecture is a choice on these axes:

| Axis | Options |
|---|---|
| **Control** | Centralized (one boss) vs decentralized (peers decide) |
| **Communication** | Through a coordinator vs direct agent-to-agent vs shared state |
| **Topology** | Flat vs layered (hierarchy) |

```
SUPERVISOR           HIERARCHICAL            COLLABORATIVE (network / swarm)

     [S]                  [Top]                 [A] <--> [B]
    / | \               /      \                 ^ \    / ^
  [A][B][C]          [S1]     [S2]               |  [C]   |
                     / \       / \               +--[D]---+
                   [A] [B]   [C] [D]
 star topology        tree topology          graph / mesh topology
 (one hub)            (hubs of hubs)         (no fixed hub)
```

---

## 2. Supervisor Architecture

**One supervisor agent delegates to specialist worker agents and coordinates their outputs.** It is the **hub-and-spoke (star)** pattern.

### How it works

```
User -> Supervisor -> picks worker -> Worker does task -> returns to Supervisor
                 ^                                              |
                 +----------- decides next or FINISH <---------+
```

1. Supervisor reads the task and conversation so far.
2. It decides **which worker** acts next (or that the task is done).
3. The worker runs (usually with its own tools) and reports back.
4. Control **always returns to the supervisor**. Workers don't talk to each other.
5. The supervisor synthesizes the final answer.

### Why use it

- **Simple mental model and easy to debug**: one place makes every routing decision.
- Workers stay **specialized**: researcher, coder, writer, SQL agent.
- Central control means you can enforce rules, budgets, and approvals in one spot.

### Where it breaks

- The supervisor is a **bottleneck and single point of failure** (bad routing means a bad run).
- Every step passes through it, so **extra LLM call per hop** (cost and latency).
- Supervisor context grows as all worker output flows through it.
- Workers can't coordinate directly, so cross-worker dependencies are awkward.

### Two ways to implement delegation

| Style | How | Notes |
|---|---|---|
| **Routing node** | Supervisor outputs a structured decision (`next: "researcher"`) and the graph routes there | Explicit, easy to control |
| **Agents as tools** | Each worker is wrapped as a **tool** the supervisor calls; the supervisor is a normal tool-calling agent | Flexible, and the supervisor can call several in parallel |

### From scratch in LangGraph

```python
from typing import Literal
from pydantic import BaseModel
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.types import Command

llm = init_chat_model("gpt-4o-mini", model_provider="openai", temperature=0)

# ---- Workers: small, focused agents ----
researcher = create_agent(llm, tools=[search_tool],
                          system_prompt="You research facts. Return concise findings.")
writer = create_agent(llm, tools=[],
                      system_prompt="You write clear summaries from the facts given.")

def make_worker_node(name, agent):
    def node(state: MessagesState) -> Command[Literal["supervisor"]]:
        result = agent.invoke(state)
        last = result["messages"][-1].content
        return Command(
            update={"messages": [HumanMessage(content=last, name=name)]},
            goto="supervisor",                      # ALWAYS report back to the boss
        )
    return node

# ---- Supervisor: structured routing decision ----
class Route(BaseModel):
    next: Literal["researcher", "writer", "FINISH"]

def supervisor(state: MessagesState) -> Command[Literal["researcher", "writer", "__end__"]]:
    system = ("You are a supervisor managing: researcher, writer. "
              "Decide who acts next. Reply FINISH when the task is complete.")
    decision = llm.with_structured_output(Route).invoke(
        [{"role": "system", "content": system}] + state["messages"]
    )
    return Command(goto=END if decision.next == "FINISH" else decision.next)

builder = StateGraph(MessagesState)
builder.add_node("supervisor", supervisor)
builder.add_node("researcher", make_worker_node("researcher", researcher))
builder.add_node("writer", make_worker_node("writer", writer))
builder.add_edge(START, "supervisor")
graph = builder.compile()                           # no static edges needed: Command routes

graph.invoke({"messages": [("user", "Research RAG and write a short summary")]})
```

**Prebuilt shortcut:** the `langgraph-supervisor` package provides `create_supervisor(agents=[...], model=..., prompt=...)`. It is fast to set up, but the from-scratch version teaches you what happens inside.

### Supervisor with "agents as tools" (context control)

```python
from langchain_core.tools import tool

@tool
def ask_researcher(request: str) -> str:
    """Delegate a research question to the research specialist."""
    result = researcher.invoke({"messages": [("user", request)]})
    return result["messages"][-1].content           # only the FINAL answer returns

supervisor_agent = create_agent(llm, tools=[ask_researcher, ask_writer],
                                system_prompt="Coordinate specialists to answer the user.")
```
Benefit: the worker's long internal tool-call history **never pollutes the supervisor's context**. Only its final answer comes back.

### Design tips

- Give each worker a **clear, non-overlapping description** (the supervisor routes based on it).
- Decide what the supervisor sees: the **full worker history** (more info, more tokens) or **only final outputs** (cleaner, cheaper).
- Add a **max-iterations guard** to prevent routing loops.
- Make `FINISH` explicit, and let the supervisor (or a separate "synthesizer") produce the final answer.

---

## 3. Hierarchical Architecture

**A supervisor of supervisors.** Teams of agents, each with its own team lead, are coordinated by a top-level supervisor. It is a **tree**.

### The problem it solves

A single supervisor with 15 workers faces the same overload as a single agent with 30 tools: too many choices, so poor routing. **Hierarchy = divide and conquer for the supervisor itself.**

```
                  Top Supervisor
                 /              \
        Research Team          Writing Team
        (Supervisor A)         (Supervisor B)
        /     |     \          /      \
   WebSearch  Papers  DB     Drafter  Editor
```

### How it works

1. The top supervisor sees only **teams** (coarse choices: "research" or "writing"), not individual workers.
2. A team supervisor decides **within its team**.
3. Each team is typically a **compiled subgraph** used as a node in the parent graph.
4. Results flow back up: worker, team supervisor, top supervisor.

### Why use it

- **Scales** to many agents without overwhelming any single router.
- **Encapsulation**: a team is a black box with a clean interface, so teams can be built, tested, and owned independently.
- **Context isolation per level**: the top supervisor doesn't see low-level details.
- Mirrors real organizations (departments, managers, ICs).

### Where it breaks

- **Latency and cost multiply** with depth (each level adds LLM calls).
- Information gets **lost or distorted** as it passes up and down the chain (like a game of telephone).
- Over-engineering: for fewer than about 5-6 agents a flat supervisor is usually better.
- Harder to trace and debug through several layers.

### LangGraph implementation: teams as subgraphs

```python
# ---- Build each team as its own supervisor graph (see Supervisor section) ----
research_team = build_supervisor_graph(workers=["web", "papers"])   # compiled StateGraph
writing_team  = build_supervisor_graph(workers=["drafter", "editor"])

# ---- Top-level supervisor routes between TEAMS ----
class TeamRoute(BaseModel):
    next: Literal["research_team", "writing_team", "FINISH"]

def top_supervisor(state: MessagesState) -> Command[Literal["research_team", "writing_team", "__end__"]]:
    d = llm.with_structured_output(TeamRoute).invoke(
        [{"role": "system", "content": "Route between teams or FINISH."}] + state["messages"]
    )
    return Command(goto=END if d.next == "FINISH" else d.next)

def call_team(team_graph, name):
    def node(state: MessagesState) -> Command[Literal["top_supervisor"]]:
        out = team_graph.invoke({"messages": state["messages"]})
        return Command(
            update={"messages": [HumanMessage(content=out["messages"][-1].content, name=name)]},
            goto="top_supervisor",
        )
    return node

top = StateGraph(MessagesState)
top.add_node("top_supervisor", top_supervisor)
top.add_node("research_team", call_team(research_team, "research_team"))
top.add_node("writing_team", call_team(writing_team, "writing_team"))
top.add_edge(START, "top_supervisor")
hierarchy = top.compile()
```

Key LangGraph pieces: **subgraphs** (teams), **`Command`** (routing), and **`Command.PARENT`** if a team node needs to jump to a node in the parent graph. See the [LangGraph README](../langgraph).

### Hierarchy vs flat supervisor

| | Flat supervisor | Hierarchical |
|---|---|---|
| Agents | up to about 5-8 | Many (10+) |
| Routing complexity | One decision among all | Decisions per level |
| Cost / latency | Lower | Higher |
| Modularity | Medium | High (teams are black boxes) |

---

## 4. Collaborative Architecture

**Agents communicate and exchange work directly as peers.** There is **no permanent boss**. Control is decentralized: each agent decides who goes next, or all work against shared state.

This is a family of patterns, not one design:

### 4a. Network / Swarm (handoffs between peers)

Any agent can **hand off** to any other. The **currently active agent decides** who is next. The system remembers who was last active so the conversation continues with them.

```
User -> Triage Agent -> (hands off) -> Billing Agent -> (hands off) -> Tech Support Agent
                              ^______________________________________|
```

```python
from langgraph.prebuilt import create_react_agent        # or langchain.agents.create_agent
from langgraph_swarm import create_handoff_tool, create_swarm
from langgraph.checkpoint.memory import InMemorySaver

transfer_to_billing = create_handoff_tool(agent_name="billing", description="Billing questions")
transfer_to_support = create_handoff_tool(agent_name="support", description="Technical problems")

triage  = create_react_agent(llm, [transfer_to_billing, transfer_to_support], prompt="Route the user.", name="triage")
billing = create_react_agent(llm, [refund_tool, transfer_to_support], prompt="Handle billing.", name="billing")
support = create_react_agent(llm, [diagnose_tool, transfer_to_billing], prompt="Handle tech issues.", name="support")

app = create_swarm([triage, billing, support], default_active_agent="triage").compile(checkpointer=InMemorySaver())
```

A handoff tool is just a tool that returns `Command(goto=other_agent, graph=Command.PARENT, update=...)`. It **transfers control** and passes context.

**Best for:** customer support, conversational flows where the *user talks to the specialist directly* and the specialist changes over time.

### 4b. Shared workspace / blackboard

Agents don't message each other. They **read and write a shared state** (the blackboard), and each acts when it sees something relevant.

```python
class State(TypedDict):
    draft: str
    critique: str
    facts: Annotated[list[str], operator.add]   # reducer so parallel agents can append
```
The shared `State` is the collaboration medium, and **reducers** make concurrent writes safe.

### 4c. Debate / critique (adversarial collaboration)

Agents **argue or review each other**: generator and critic, proposer and skeptic, multiple solvers then a judge. Used to improve quality and reduce hallucination (the evaluator-optimizer loop).

```
Generator -> Critic -> (feedback) -> Generator -> ... -> accepted -> END
```
Always **cap iterations**.

### 4d. Parallel ensemble (map-reduce)

Several agents tackle the **same or split problem in parallel**, and an aggregator merges (voting, synthesis). Implemented with `Send` or parallel edges plus a reducer.

### Why use it

- **Flexible**: no central bottleneck, and the flow adapts to the situation.
- **Natural for conversations** where the right specialist changes over time.
- Debate and critique raises **output quality** on reasoning-heavy tasks.
- **Resilient**: no single coordinator to fail.

### Where it breaks

- **Unpredictable**: hard to know the path in advance, so hard to test.
- **Infinite loops and ping-pong** (A hands to B, B hands back to A).
- **Context drift**: each handoff can lose or distort information.
- Agents may **duplicate work or contradict** each other without coordination.
- Debugging is hard (no central log of decisions) without strong tracing.

---

## 5. Side-by-side comparison

| | Supervisor | Hierarchical | Collaborative |
|---|---|---|---|
| **Control** | Centralized (one hub) | Centralized in layers | Decentralized |
| **Topology** | Star | Tree | Graph / mesh |
| **Who decides next** | Supervisor | Supervisor at each level | The active agent (or shared state) |
| **Predictability** | High | High | Low-medium |
| **Scalability (agent count)** | Low-medium | High | Medium |
| **Cost / latency** | Medium | Highest | Varies (can be lowest for handoffs) |
| **Debugging** | Easiest | Medium | Hardest |
| **Failure mode** | Bad routing, bottleneck | Telephone-game info loss | Loops, drift, contradiction |
| **Best for** | Well-defined multi-step tasks | Large systems, many teams | Conversational handoffs, debate, open-ended |

### Decision guide

```
Is the task one agent + a few tools could solve?     -> Single agent. Stop here.
Steps are known and fixed?                           -> Workflow (graph), not agents.
Clear specialists, central coordination wanted?      -> Supervisor.
Too many agents for one supervisor to route well?    -> Hierarchical.
User moves between specialists / agents must debate? -> Collaborative (swarm / critique).
Independent subtasks that can run at once?           -> Parallel (Send) + aggregator.
```

**Hybrids are normal in production.** Example: a supervisor whose workers are themselves small critique loops, or a swarm at the front desk that hands to a hierarchical team behind it.

---

## 6. Cross-cutting concerns (what separates "knows names" from "built one")

### State and context sharing
| Approach | Pros | Cons |
|---|---|---|
| Shared full message history | Maximum context | Token bloat, noise |
| Only final outputs passed up | Clean, cheap | Loses reasoning detail |
| Private agent state + shared summary | Best of both | More design effort |

### Communication protocols
- **Handoff**: transfer control plus context (`Command(goto, update)`)
- **Tool call to another agent** (agent-as-tool): return a result and keep control
- **Shared state**: indirect communication
- Pass **structured messages** (Pydantic or JSON) between agents instead of free text where possible, to reduce misinterpretation.

### Reliability
- **Termination**: explicit `FINISH`/`END`, an iteration counter, and a `recursion_limit`
- **Retries and fallbacks** per agent (`RetryPolicy`)
- **Validate** worker outputs before the next agent consumes them
- **Human-in-the-loop** (`interrupt`) before risky actions
- **Guardrails** on tools (least privilege). Treat inter-agent messages as untrusted input (prompt injection can propagate between agents).

### Memory
- **Short-term**: checkpointer (`thread_id`)
- **Long-term**: Store, shared or per-agent namespaces
- Per-agent memory: compile subgraphs with their own checkpointer or namespace

### Evaluation and observability
- Trace everything (**LangSmith**) and view the agent-by-agent trajectory
- Evaluate **each agent** and the **end-to-end** result
- Metrics: task success, number of handoffs/steps, tokens and cost, latency, loop rate
- Compare against a **single-agent baseline**. If multi-agent isn't clearly better, don't ship it.

### Cost control
- Cheap model for routing/classification, strong model for hard reasoning
- Limit the supervisor's visible context
- Cache, and cap iterations and parallelism

---

## 7. Mini case study: "Research and write a report"

| Architecture | How it would work |
|---|---|
| **Supervisor** | Supervisor sends to Researcher, then Fact-checker, then Writer, and finishes. Simple and predictable. |
| **Hierarchical** | Top supervisor sends to Research Team (web, papers, DB agents under a lead) and Writing Team (drafter + editor under a lead). Scales to big reports. |
| **Collaborative** | Writer drafts, Critic reviews, the loop repeats until approved. Researchers push facts to a shared workspace as they find them. |

Same task, three shapes, with different trade-offs in control, cost, and quality.

---

## Interview Q&A

**Q: What is a multi-agent system and why use one?**
Several specialized LLM agents cooperating on a task. It helps with tool overload, context bloat, specialization, parallelism, and per-role model choice. The cost is more LLM calls, latency, and failure modes, so I'd start with a single agent and move to multi-agent only when I hit those limits.

**Q: Explain the supervisor architecture.**
A central agent decides which specialist acts next, workers report back to it, and it synthesizes the final answer (hub-and-spoke). It is predictable and easy to debug, but it is a bottleneck, adds a call per hop, and its context grows with worker outputs.

**Q: How do you implement a supervisor in LangGraph?**
Either a **routing node** (structured output picks `next`, with `Command(goto=...)`, and workers always return to the supervisor), or **agents-as-tools** where each worker is a tool the supervisor calls. Or use the `create_supervisor` prebuilt.

**Q: Supervisor routing vs agents-as-tools?**
Routing makes control flow explicit as graph edges, and the supervisor sees the worker's messages. Agents-as-tools keeps worker internals hidden (only the final answer returns), supports parallel tool calls, and keeps the supervisor's context small.

**Q: When would you choose hierarchical over a flat supervisor?**
When there are too many agents for a single router to choose well (roughly beyond 6-8), or when teams should be independently owned and encapsulated. Hierarchy lets each supervisor make a small decision, using subgraphs per team. The cost is more latency and the risk of information loss between layers.

**Q: What are the downsides of hierarchical systems?**
Latency and tokens multiply per level, context distorts as it moves up and down, tracing is harder, and it can be over-engineering for small problems.

**Q: What is a collaborative / network architecture?**
Peer agents with no permanent coordinator. Each agent decides who goes next (handoffs/swarm), or they coordinate through shared state (blackboard), or they critique each other (debate), or they work in parallel and merge. It is flexible and resilient but less predictable and harder to debug.

**Q: How does a handoff work in LangGraph?**
A handoff tool returns `Command(goto=<other_agent>, graph=Command.PARENT, update={...})`, so it transfers control to a peer in the parent graph and passes context. `langgraph-swarm` wraps this and tracks the last active agent.

**Q: Supervisor vs swarm: how do you choose?**
Supervisor when you want central control, an audit trail, and predictable orchestration. Swarm when the user should converse directly with whichever specialist is relevant and the system should hand off dynamically. Swarm gives lower latency per turn (no hub hop) but less control.

**Q: How do agents share information?**
Via shared graph state (with reducers for concurrent writes), via message passing/handoffs, or via a long-term Store. The key design decision is **how much context each agent sees**, because too much wastes tokens and too little breaks the task.

**Q: How do you prevent infinite loops in agent systems?**
Explicit termination criteria, an iteration counter in state, `recursion_limit`, a max number of handoffs, and a supervisor rule to `FINISH`. Also detect ping-pong (A to B to A) and add tests for it.

**Q: What are the main failure modes?**
Wrong routing, lost context across handoffs, agents duplicating or contradicting each other, loops, cascading errors from one agent's bad output, prompt injection propagating between agents, and cost blow-up.

**Q: How do you debug a multi-agent system?**
Full tracing (LangSmith) to see each agent's input, output, tool calls, and routing decisions. Test agents in isolation first, then pairwise handoffs, then end-to-end. Use structured outputs between agents to make bad handoffs visible.

**Q: How do you evaluate one?**
Evaluate each agent (tool-selection accuracy, output quality) and the whole system (task success, steps, tokens, cost, latency). Benchmark against a single-agent baseline to prove multi-agent is worth the complexity.

**Q: How do you add human-in-the-loop?**
Use `interrupt()` in a node (e.g., before a worker takes a risky action or before the supervisor finalizes), with a checkpointer and `thread_id`, then resume with `Command(resume=...)`.

**Q: How do you manage cost?**
Cheap models for routing, strong models for reasoning, trim what the supervisor sees, cap iterations, parallelize only where beneficial, and cache.

**Q: When is multi-agent a bad idea?**
When the task is simple, when steps are fixed (use a workflow), when agents need tightly shared decision context (e.g., many agents editing the same code), or when latency or cost budgets are tight.

**Q: Design question: customer-support system for a large company.**
Front-line **triage agent** classifies intent and hands off (swarm) to specialists (billing, tech support, account). Each specialist has a small toolset and a handoff tool for escalation. Risky actions (refunds above a threshold) go through `interrupt` for human approval. A checkpointer keeps the conversation per `thread_id`, a Store keeps customer preferences, and LangSmith traces the system. If the company grows to many departments, group the agents into **teams behind a hierarchical router**.

**Q: Design question: autonomous research assistant.**
A supervisor (or orchestrator) plans subquestions, uses `Send` to spawn parallel researcher workers (map), a synthesizer merges the findings (reduce), and a critic agent checks the citations and loops back for gaps, with an iteration cap. Cheap model for workers, stronger model for synthesis.

## Related topics

[LangChain](../langchain) | [LangGraph](../langgraph) | RAG: Basic, Advanced, Evaluation
