# Adaptive ChainRAG Flow Documentation

## Overview
Adaptive ChainRAG combines ChainRAG's sentence graph structure with Adaptive RAG's tree-based query decomposition to answer multi-hop questions.

---

## Key Differences: ChainRAG vs Adaptive ChainRAG

### **ChainRAG (Original)**
1. **Retrieval Method**:
   - Uses sentence-level graph with entity connections
   - Retrieves sentences based on embedding similarity + graph expansion
   - Top-100 candidates → rerank → top-k selection

2. **Question Processing**:
   - **HAS decomposition** using `decompose_question()` LLM call
   - Processes sub-questions **sequentially** (one after another)
   - Uses pronoun/reference resolution (e.g., "this", "that", "the")
   - Simple context chaining between sub-questions

3. **Structure**:
   - Sequential flow: Question → Decompose → For each sub-q: Retrieve → Answer → Next
   - **Flat structure** - no tree/graph, just a list of sub-questions
   - Two final answers: one using sub-answers, one using all context directly

4. **Components**:
   - `sentence_graph.py` - builds entity graph from sentences
   - `ChainRAG/retrieval.py` - main retrieval logic
   - Uses TF-IDF for entity extraction
   - BGE-M3 embeddings for sentences

---

### **Adaptive ChainRAG (Hybrid System)**
1. **Retrieval Method**:
   - **Inherits ChainRAG's sentence graph** for retrieval
   - Same embedding + graph expansion strategy (top-100 → rerank → top-k)
   - Retrieval happens **multiple times** for each node in the tree

2. **Question Processing**:
   - **Uses same `decompose_question()` LLM call** as ChainRAG
   - **DIFFERENT**: Tree/graph structure with parent-child QueryNode relationships
   - Sub-questions can have **bracketed placeholders** (e.g., `[the producer]`)
   - **LLM-based placeholder resolution** (not simple pronoun matching)

3. **Structure**:
   - **Tree structure** with QueryNode objects (not flat list)
   - **DFS (Depth-First Search) traversal** strategy
   - Bottom-up answer synthesis from leaf nodes to root
   - **Recursive decomposition** - sub-questions can be further decomposed if needed
   - **Adaptive retrieval** - retries with more docs if "not enough information"
   - **NEW: Re-planning mechanism** - generates new decomposition strategy when stuck
   - **NEW: Loop detection** - detects when answers are stuck (using similarity threshold)
   - **NEW: Strict single-doc mode** - enforces exactly 1 document citation per answer

4. **Components**:
   - **Uses ChainRAG's retrieval** (`ChainAdaptiveRAG` inherits from `AdaptiveRAG`)
   - `adaptive_rag.py` - decomposition and graph logic
   - `adaptive_retrieval.py` - bridge between ChainRAG and AdaptiveRAG
   - `simple_rag.py` - base LLM wrapper
   - `adaptive_prompt.py` - centralized prompt templates

---

### **Visual Comparison**

#### ChainRAG (Original):
```
Question
  ↓
Decompose (LLM) → [Sub-Q1, Sub-Q2, Sub-Q3] (flat list)
  ↓
Build Sentence Graph (once for whole context)
  ↓
For each sub-question (sequential):
  ├─ Retrieve top-k sentences (embedding + rerank)
  ├─ Check if can answer
  ├─ If not: expand with 1-hop neighbors
  ├─ Resolve pronouns using previous answers
  └─ Generate answer
  ↓
Generate 2 final answers:
  ├─ Using sub-answers
  └─ Using all context directly
```

#### Adaptive ChainRAG (Tree-based):
```
Question (Root Node)
  ↓
Decompose (LLM) → Create QueryNode tree with placeholders
  ↓
Build Sentence Graph (once for whole context)
  ↓
DFS Traversal of QueryNode tree:
  For each node:
    ├─ Resolve [placeholders] using sibling answers (LLM)
    ├─ Retrieve top-k sentences (same as ChainRAG)
    ├─ Generate structured answer (single-doc or multi-doc mode)
    ├─ If "not enough info": retry with more docs
    ├─ If answer loop detected: mark as insufficient (re-plan trigger)
    ├─ If max retries reached & enable_replan=True:
    │    └─ Generate NEW decomposition strategy (LLM)
    ├─ If LLM suggests decomposition: create child nodes (recursive)
    └─ Store answer in node
  ↓
Bottom-up synthesis:
  ├─ Synthesize non-leaf nodes from children (LLM)
  └─ Generate final answer from root's children (LLM)
```

---

### **Key Differences Summary Table**

| Feature | ChainRAG | Adaptive ChainRAG |
|---------|----------|-------------------|
| **Decomposition** | ✅ Yes (`decompose_question()`) | ✅ Yes (same LLM call) |
| **Structure** | Flat list of sub-questions | Tree of QueryNode objects |
| **Traversal** | Sequential (linear) | **DFS (Depth-First Search)** |
| **Placeholders** | Pronoun resolution ("this", "that") | Bracketed placeholders `[entity]` |
| **Resolution Method** | Simple string matching | LLM-based query rewriting |
| **Recursive Decomp** | ❌ No (single-level) | ✅ Yes (can decompose sub-qs) |
| **Retry Logic** | Check if can answer → expand neighbors | Retry with more docs up to max_replans |
| **Re-planning** | ❌ No | ✅ Yes (generates new decomposition when stuck) |
| **Loop Detection** | ❌ No | ✅ Yes (similarity-based, threshold=0.85) |
| **Citation Mode** | Multiple docs per answer | Multi-doc OR strict single-doc mode |
| **Dynamic Decomposition** | ❌ No | ✅ Yes (LLM can request breakdown mid-execution) |
| **Depth Limit** | ❌ No (single level only) | ✅ Yes (configurable max_depth=5) |
| **Final Answer** | 2 answers (with/without sub-qs) | 1 synthesized answer from tree |
| **Graph Used For** | Neighbor expansion only | Same (neighbor expansion) |
| **Sentence Graph** | ✅ Built once | ✅ Built once (inherited) |

### **Key Innovation**
**Adaptive ChainRAG = ChainRAG's sentence retrieval + Tree-based adaptive reasoning**

- **Both use**: Same sentence graph, same decomposition function, same retrieval strategy
- **ChainRAG**: Flat sequential processing, pronoun resolution
- **Adaptive ChainRAG**: Tree structure, recursive decomposition, LLM-based placeholder resolution, bottom-up synthesis

**Main Advantage**: Can handle deeper multi-hop reasoning with recursive decomposition and adaptive retries, while ChainRAG is limited to single-level decomposition with sequential processing.

---

## Complete Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                     ADAPTIVE CHAINRAG SYSTEM                        │
└─────────────────────────────────────────────────────────────────────┘

┌───────────────┐
│ 1. INPUT      │
│ - Question    │
│ - Context     │
│   (documents) │
└───────┬───────┘
        │
        ▼
┌────────────────────────────────────────────────────────────────────┐
│ 2. SENTENCE GRAPH CONSTRUCTION (ChainRAG Component)               │
│ File: sentence_graph.py, adaptive_retrieval.py                    │
├────────────────────────────────────────────────────────────────────┤
│  a) Split context into sentences                                  │
│     - split_into_sentences()                                      │
│                                                                    │
│  b) Build entity graph                                            │
│     - construct_entity_graph()                                    │
│     - Extract entities using TF-IDF                               │
│     - Create graph edges between sentences sharing entities       │
│     - Generate sentence embeddings (BGE-M3 model, 1024-dim)       │
│     - Cache embeddings for efficiency                             │
│                                                                    │
│  c) Each sentence becomes a "document" for retrieval              │
│     - Documents = [{id: 'sent_0', text: sentence}, ...]           │
│                                                                    │
│  Result: Sentence graph with ~489 texts embedded per question     │
└───────────────────────────────┬────────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────────┐
│ 3. ADAPTIVE RAG INITIALIZATION                                    │
│ File: adaptive_retrieval.py (ChainAdaptiveRAG class)              │
├────────────────────────────────────────────────────────────────────┤
│  - Inherits from AdaptiveRAG (simple_rag.py)                      │
│  - Overrides retrieve() to use graph-based retrieval              │
│  - Uses ChainRAG sentence embeddings instead of document embeddings│
└───────────────────────────────┬────────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────────┐
│ 4. QUESTION PROCESSING BEGINS                                     │
│ Method: answer_question()                                         │
│ File: adaptive_rag.py (AdaptiveRAG class)                         │
└───────────────────────────────┬────────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────────┐
│ 5. INITIAL DECOMPOSITION                                          │
│ Method: decompose_question()                                      │
│ File: simple_rag.py                                               │
├────────────────────────────────────────────────────────────────────┤
│  Input: "Who plays the wife of the producer of                    │
│          Here Comes the Boom in Grown Ups?"                       │
│                                                                    │
│  LLM Call: Decompose into sub-questions with dependencies         │
│            using bracketed placeholders [description]             │
│                                                                    │
│  Output: [                                                         │
│    "Who produced Here Comes the Boom?",                           │
│    "Who plays the wife of [the producer] in Grown Ups?"          │
│  ]                                                                 │
│                                                                    │
│  Result: Create QueryNode graph structure                         │
│    - Root node (original question)                                │
│    - Level 1 child nodes (sub-questions)                          │
│    - Average: 2.36 leaf nodes per question                        │
└───────────────────────────────┬────────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────────┐
│ 6. GRAPH TRAVERSAL STRATEGY                                       │
│ Method: _process_dfs() - DFS (Depth-First Search)                │
├────────────────────────────────────────────────────────────────────┤
│  DFS: Process each sub-question completely before moving to next  │
│       child → grandchildren → siblings                            │
│       - Ensures all dependencies resolved before dependent nodes  │
│       - Enables immediate use of sibling answers for placeholders │
│                                                                    │
│  Average max depth: 1.00 (mostly single level decomposition)      │
└───────────────────────────────┬────────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────────┐
│ 7. FOR EACH SUB-QUESTION NODE                                     │
└───────────────────────────────┬────────────────────────────────────┘
                                │
        ┌───────────────────────┴────────────────────────┐
        ▼                                                ▼
┌──────────────────────────────┐   ┌─────────────────────────────────┐
│ 7a. RESOLVE PLACEHOLDERS     │   │ 7b. RETRIEVE DOCUMENTS          │
│ Method: _replace_placeholders│   │ Method: retrieve()              │
├──────────────────────────────┤   ├─────────────────────────────────┤
│ If sub-query has [placeholder]│   │ Hybrid Retrieval Strategy:      │
│                              │   │                                 │
│ Context: Previous sibling    │   │ Step 1: Embedding similarity    │
│          answers             │   │   - Encode query with BGE-M3    │
│                              │   │   - Cosine similarity with      │
│ LLM Call: Rewrite query      │   │     sentence embeddings         │
│   Replace [the producer]     │   │   - Get top-k sentences         │
│   with actual answer         │   │                                 │
│                              │   │ Step 2: Graph expansion         │
│ Result: Self-contained query │   │   - For top 3 sentences         │
│                              │   │   - Get 1-hop neighbors in graph│
│                              │   │   - Add connected sentences     │
│                              │   │                                 │
│                              │   │ Step 3: Return 2x top_k docs    │
│                              │   │   - Default: top_k=3 → return 6 │
└──────────────┬───────────────┘   └─────────────┬───────────────────┘
               │                                 │
               └─────────────┬───────────────────┘
                             ▼
        ┌────────────────────────────────────────────────┐
        │ 8. ATTEMPT TO ANSWER NODE                      │
        │ Method: _attempt_answer()                      │
        │ Max replans: 3 (default)                       │
        └────────────────────────────────────────────────┘
                             │
                             ▼
        ┌────────────────────────────────────────────────┐
        │ 9. GENERATE STRUCTURED ANSWER                  │
        │ Method: generate_structured_answer()           │
        │ File: simple_rag.py                            │
        ├────────────────────────────────────────────────┤
        │ LLM Call with:                                 │
        │   - Query                                      │
        │   - Retrieved documents                        │
        │   - Previous answers (context)                 │
        │                                                │
        │ Prompt asks for JSON response:                 │
        │ {                                              │
        │   "answer": "...",                             │
        │   "reasoning": "...",                          │
        │   "cited_from": "doc_id",                      │
        │   "sub_queries": [],  // if needs decomp      │
        │   "has_info": true/false                       │
        │ }                                              │
        └────────────────────────────────────────────────┘
                             │
                             ▼
        ┌────────────────────────────────────────────────┐
        │ 10. DECISION TREE                              │
        ├────────────────────────────────────────────────┤
        │ Case 1: Has enough info?                       │
        │   YES → Store answer, mark node complete       │
        │                                                │
        │ Case 2: Answer loop detected?                  │
        │   (NEW) Check similarity with previous answer  │
        │   If similarity >= 0.85:                       │
        │     → Mark as insufficient                     │
        │     → Trigger retry/re-plan                    │
        │                                                │
        │ Case 3: Not enough info?                       │
        │   → Retry with more docs (top_k + 2)           │
        │   → Still not enough?                          │
        │     → Increment retry_count                    │
        │     → If retry_count > max_replans:            │
        │         (NEW) Try re-planning if enabled:      │
        │           - Gather attempted sub-queries       │
        │           - Collect failure reasons            │
        │           - LLM generates NEW decomposition    │
        │           - Create child nodes with new plan   │
        │         If re-planning fails or disabled:      │
        │           Mark as failed                       │
        │           Answer = "Not enough information"    │
        │           (0.65 failed nodes avg per question) │
        │                                                │
        │ Case 4: LLM suggests sub_queries?              │
        │   (strict_single_doc mode or normal mode)      │
        │   → Create child nodes                         │
        │   → Process them (recursive decomposition)     │
        └────────────────────────────────────────────────┘
                             │
                             ▼
┌────────────────────────────────────────────────────────────────────┐
│ 11. AFTER ALL NODES PROCESSED                                     │
│ Method: _synthesize_answers()                                     │
├────────────────────────────────────────────────────────────────────┤
│  Bottom-up traversal (leaves → root):                             │
│                                                                    │
│  For non-leaf nodes:                                              │
│    Collect all child answers                                      │
│    LLM Call: Synthesize parent answer from children               │
│                                                                    │
│  Leaf nodes already have answers from Step 9                      │
└───────────────────────────────┬────────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────────┐
│ 12. GENERATE FINAL ANSWER                                         │
│ Method: _generate_final_answer()                                  │
├────────────────────────────────────────────────────────────────────┤
│  Collect all root-level child answers                             │
│                                                                    │
│  LLM Call: Synthesize final answer from sub-answers               │
│    Prompt: "Based on these sub-answers, answer the                │
│             original question with fewest words"                  │
│                                                                    │
│  Returns: (final_answer, final_reasoning)                         │
└───────────────────────────────┬────────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────────┐
│ 13. BUILD GRAPH STRUCTURE FOR OUTPUT                              │
│ Method: _build_graph_structure()                                  │
├────────────────────────────────────────────────────────────────────┤
│  Metrics calculated:                                              │
│    - total_nodes: 3.36 avg                                        │
│    - leaf_nodes: 2.36 avg                                         │
│    - failed_nodes: 0.65 avg                                       │
│    - max_depth: 1.00 avg                                          │
│    - total_edges: decomposition + dependency edges                │
│                                                                    │
│  Graph structure:                                                 │
│    - nodes: list of QueryNode objects                             │
│    - edges: {from, to, type: 'decomposition'/'dependency'}        │
│    - metrics: statistics                                          │
└───────────────────────────────┬────────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────────┐
│ 14. SAVE RESULTS                                                  │
│ File: retrieval.py (adaptive_chain_rag function)                  │
├────────────────────────────────────────────────────────────────────┤
│  Output JSON:                                                     │
│  {                                                                │
│    "question_id": 0,                                              │
│    "question": "...",                                             │
│    "expected_answer": [...],                                      │
│    "final_answer": "...",                                         │
│    "reasoning": "...",                                            │
│    "initial_decomposition": [...],                               │
│    "graph_metrics": {...},                                        │
│    "graph_nodes": [...],                                          │
│    "graph_edges": [...],                                          │
│    "processing_time": 30.03,  # seconds avg                      │
│    "strategy": "dfs",                                             │
│    "model_calls": {                                               │
│      "gemini_llm_calls": 0,  # tracking broken                   │
│      "bge_m3_embedding_calls": 1,                                 │
│      "bge_m3_texts_embedded": 489  # avg                          │
│    }                                                              │
│  }                                                                │
│                                                                   │
│  Save to: processed_data/musique/adaptive/results.jsonl          │
│                                                                   │
│  Visualizations saved to: question_{id}_viz/                     │
│    - tree.txt (ASCII tree)                                       │
│    - graph.json (JSON structure)                                 │
│    - graph.md (Mermaid diagram)                                  │
└────────────────────────────────────────────────────────────────────┘

## Key Components by File

### 1. retrieval.py
- `adaptive_chain_rag()`: Main entry point
- Loads dataset, iterates questions
- Creates ChainAdaptiveRAG instance per question
- Saves results and visualizations

### 2. adaptive_retrieval.py
- `ChainAdaptiveRAG`: Bridges ChainRAG + Adaptive RAG
- `create_chain_adaptive_rag()`: Factory function
- Overrides `retrieve()` for graph-based retrieval

### 3. adaptive_rag.py
- `AdaptiveRAG`: Core adaptive algorithm
- `QueryNode`: Graph node structure with loop detection tracking
- `answer_question()`: Main orchestrator
- `_process_dfs()`: DFS (Depth-First Search) traversal strategy
- `_attempt_answer()`: Try to answer each node with re-planning
- `_synthesize_answers()`: Bottom-up synthesis
- `_generate_final_answer()`: Final answer generation
- `generate_single_doc_answer()`: Strict single-document citation mode
- `_calculate_answer_similarity()`: Loop detection using difflib
- `_is_answer_stuck()`: Check if answer is stuck in a loop

### 4. adaptive_prompt.py
- `get_placeholder_rewrite_prompt()`: Resolve bracketed placeholders
- `get_synthesis_prompt()`: Synthesize answer from child nodes
- `get_final_answer_prompt()`: Generate final answer from root children
- `get_single_doc_answer_prompt()`: Strict single-doc citation prompt
- `get_replan_prompt()`: Generate new decomposition when stuck

### 5. simple_rag.py
- `SimpleRAG`: Base class
- `decompose_question()`: LLM-based decomposition
- `generate_structured_answer()`: Answer with citation
- Global LLM provider initialization

### 6. sentence_graph.py
- `split_into_sentences()`: Text splitting
- `construct_entity_graph()`: Graph construction
- Entity extraction with TF-IDF

### 7. LLM.py (ChainRAG-specific)
- `custom_llm()`: LLM wrapper with call tracking
- `CustomEmbeddings`: Embedding wrapper
- Model call counters (currently not tracked properly)

## New Features (Latest Updates)

### 1. Re-planning Mechanism
**Purpose**: Generate new decomposition strategy when stuck after max retries

**Trigger Conditions**:
- `retry_count > max_replans` (default: 3)
- `enable_replan=True` (default: True)
- `replan_count < 1` (limit: 1 re-plan per node)
- `node.depth < max_depth - 1` (must have room for decomposition)

**Process**:
1. Gather attempted sub-queries from siblings
2. Collect failure reasons and contexts
3. Summarize retrieved documents
4. Call `get_replan_prompt()` with:
   - Original query
   - Attempted sub-queries list
   - Failed attempts with reasons
   - Retrieved context summary
5. LLM returns new decomposition strategy with sub-queries
6. Create child nodes with new plan
7. Process new decomposition via DFS

**Prompt Output** (`adaptive_rag.py:753-777`):
```json
{
  "analysis": "why the previous plan didn't work",
  "new_strategy": "explanation of the new approach",
  "sub_queries": ["new sub-query 1", "new sub-query 2", ...],
  "reasoning": "why this new plan should work better"
}
```

### 2. Loop Detection
**Purpose**: Detect when answers are stuck (same answer repeated)

**Implementation** (`adaptive_rag.py:322-359`):
- Uses `difflib.SequenceMatcher` to calculate answer similarity
- Stores `node.previous_answer` for comparison
- Threshold: `similarity_threshold=0.85` (default, configurable)
- Triggers retry/re-plan when detected

**Process**:
1. After generating answer, check if `node.previous_answer` exists
2. Calculate similarity: `difflib.SequenceMatcher(None, answer1, answer2).ratio()`
3. If `similarity >= 0.85`: mark as insufficient
4. Store current answer as `previous_answer` for next iteration
5. Increment retry counter and continue loop

### 3. Strict Single-Document Citation Mode
**Purpose**: Enforce exactly 1 document citation per answer

**Activation**: Set `strict_single_doc=True` in `AdaptiveRAG.__init__()`

**Behavior** (`adaptive_rag.py:361-436`):
- Uses `generate_single_doc_answer()` instead of `generate_structured_answer()`
- Prompts LLM to cite from EXACTLY 1 document only
- If multiple documents needed, LLM requests breakdown into smaller queries

**Prompt Output**:
```json
{
  "needs_breakdown": true/false,
  "sub_queries": ["sub-query 1", ...],  // if needs_breakdown=true
  "answer": "the answer",
  "reasoning": "thinking process",
  "cited_from": "doc_id",  // exactly ONE document ID
  "has_info": true/false
}
```

**Dynamic Decomposition**:
- If `needs_breakdown=true`, creates child nodes mid-execution
- Immediately processes children via DFS
- Enables adaptive query refinement based on available documents

### 4. Centralized Prompt Management
**File**: `adaptive_prompt.py` (178 lines)

**Prompts**:
1. `get_placeholder_rewrite_prompt()` - Resolve `[placeholders]`
2. `get_synthesis_prompt()` - Synthesize from child answers
3. `get_final_answer_prompt()` - Generate final answer
4. `get_single_doc_answer_prompt()` - Strict single-doc mode
5. `get_replan_prompt()` - Re-planning when stuck

**Benefits**:
- Easier to version and maintain prompts
- Consistent JSON schema across all LLM calls
- Separation of concerns (logic vs. prompts)

## Performance Metrics (200 questions)

- **Success Rate**: 99.5% (199/200)
- **Exact Match**: 31.16% (62/199)
- **F1 Score**: 0.3619
- **Avg Processing Time**: 30.03 seconds/question
- **Avg Graph Nodes**: 3.36
- **Avg Graph Depth**: 1.00
- **Avg Texts Embedded**: 489 per question

## Known Issues

1. **LLM Call Tracking**: Gemini calls show as 0 because AdaptiveRAG uses
   `self.llm.generate()` directly instead of `custom_llm()` wrapper

2. **High "Not Enough Information" Rate**: 35.7% of questions get this answer
   despite having ground truth (retrieval or reasoning failure)

3. **Shallow Graphs**: Most decompositions are single-level (depth=1),
   suggesting questions could be decomposed more deeply

4. **Graph Metrics All Zero**: Graph construction may not be recording
   node/edge metrics properly in the output

## Recent Improvements Implemented

1. ✅ **Centralized Prompt Management**: Moved all prompts to `adaptive_prompt.py`
2. ✅ **Re-planning Mechanism**: System can generate new decomposition when stuck
3. ✅ **Loop Detection**: Detects when answers repeat using similarity matching
4. ✅ **Strict Single-Doc Mode**: Option to enforce single-document citations
5. ✅ **Dynamic Decomposition**: LLM can request breakdown mid-execution

## Future Improvements Suggested

1. Fix LLM call tracking by wrapping all LLM calls through `custom_llm()`
2. Improve retrieval to reduce "Not enough information" responses
3. Add hop count detection for question type classification
4. Enable deeper decomposition for complex questions (current avg depth: 1.00)
5. Fix graph metrics recording
6. Test re-planning mechanism on complex multi-hop questions
7. Evaluate strict single-doc mode vs. multi-doc mode performance
