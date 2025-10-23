# Graph-Based Adaptive RAG - Complete Guide

## Overview

The Graph-Based Adaptive RAG system transforms multi-hop question answering from a linear process into a **graph structure** where:

- **Nodes** = Queries (original question, sub-queries, decomposed queries)
- **Edges** = Decomposition relationships (parent query → child sub-queries)
- **Leaf Nodes** = Queries answered from single documents
- **Non-Leaf Nodes** = Complex queries decomposed into simpler children

## Key Concepts

### 1. Query Graph Structure

```
Root Question: "Who was ordered to force a Tibetan assault into the region conquered by Yellow Tiger in the mid-17th century?"
│
├─[Node 1] Who was Yellow Tiger?
│  └─ Answer: "Zhang Xianzhong" (from doc: Sichuan) ✓
│
├─[Node 2] What region did Yellow Tiger conquer in the mid-17th century?
│  └─ Answer: "Sichuan" (from doc: Sichuan) ✓
│
└─[Node 3] Who ordered a Tibetan assault into that region?
   ├─[Node 3.1] Who controlled Sichuan after Yellow Tiger?
   │  └─ Answer: "Qing Dynasty" (from doc: Sichuan History) ✓
   │
   └─[Node 3.2] Who ordered military actions against Qing in Sichuan?
      └─ Answer: "Ming general Qu Neng" (from doc: Ming-Qing Wars) ✓
```

### 2. Node Types

**Leaf Nodes (✓):**
- Answered from exactly 1 document
- Have `answer`, `reasoning`, `cited_from` fields
- No children
- `is_leaf = True`

**Non-Leaf Nodes (⊕):**
- Too complex to answer from 1 document
- Decomposed into child nodes
- Answer synthesized from children
- `is_leaf = False`

**Failed Nodes (✗):**
- Max retries reached, no answer found
- `failed = True`, `answer = "Not enough information"`

## Architecture

### Core Classes

#### 1. `QueryNode`

```python
class QueryNode:
    def __init__(self, query, parent_id=None, depth=0):
        self.id = str(uuid.uuid4())[:8]  # Unique ID
        self.query = "the question text"
        self.parent_id = parent_id  # None for root
        self.children = []  # List of QueryNode objects
        self.depth = 0  # Distance from root

        # Answer fields (for leaf nodes)
        self.answer = None
        self.reasoning = None
        self.cited_from = None  # Document ID
        self.retrieved_docs = []

        # Status
        self.is_leaf = True  # False if has children
        self.failed = False  # True if max retries reached
        self.processed = False
```

#### 2. `AdaptiveRAG`

```python
class AdaptiveRAG(SimpleRAG):
    def answer_question(self, question, max_replans=3, strategy='dfs'):
        """
        Build and process query graph.

        Args:
            question: Original question
            max_replans: Max retry attempts per node
            strategy: 'dfs' or 'bfs'

        Returns:
            (final_answer, graph_structure, final_reasoning, initial_decomposition)
        """
```

### Processing Strategies

#### Depth-First Search (DFS)
```
Process node → If needs decomposition → Create children → Process children recursively
```

**Advantages:**
- Solves complex queries completely before moving to siblings
- Better for questions with dependent sub-queries
- More intuitive reasoning flow

**Example:**
```
Q: "Where did the founder of X work?"
├─ Who founded X? → Answer ✓
└─ Where did [founder] work?
   ├─ Early career? → Answer ✓
   └─ Later career? → Answer ✓
```

#### Breadth-First Search (BFS)
```
Process all nodes at depth D → Then process all nodes at depth D+1
```

**Advantages:**
- Answers all first-level queries before going deeper
- Better for parallel sub-queries
- More balanced graph

**Example:**
```
Depth 1: [Q1, Q2, Q3] → Process all
Depth 2: [Q1.1, Q1.2, Q2.1] → Process all
```

## Processing Flow

### 1. Initial Decomposition

```python
question = "Who was ordered to force a Tibetan assault..."
initial_sub_queries = decompose_question(question)
# → ["Who was Yellow Tiger?", "What region did he conquer?", "Who ordered assault?"]

root = QueryNode(question, parent_id=None, depth=0)
level_1_nodes = [QueryNode(q, parent_id=root.id, depth=1) for q in initial_sub_queries]
root.add_children(level_1_nodes)
```

### 2. Node Processing

```python
def process_node(node):
    # Retrieve documents
    docs = retrieve(node.query, top_k=3)

    # Try to answer
    result = generate_structured_answer(node.query, docs, previous_answers)

    if result['sub_queries'] and len(result['sub_queries']) > 1:
        # Needs decomposition - create children
        children = [QueryNode(q, parent_id=node.id, depth=node.depth+1)
                   for q in result['sub_queries']]
        node.add_children(children)

        # Process children (DFS) or add to queue (BFS)
        for child in children:
            process_node(child)

    elif not result['has_info']:
        # Retry with more docs
        docs = retrieve(node.query, top_k=5)
        result = generate_structured_answer(node.query, docs, previous_answers)

        if still not enough:
            # Mark as failed
            node.failed = True
            node.answer = "Not enough information"

    else:
        # Success - store answer
        node.answer = result['answer']
        node.reasoning = result['reasoning']
        node.cited_from = result['cited_from']
```

### 3. Answer Synthesis

```python
def synthesize_answers(node):
    if node.is_leaf:
        return  # Already has answer

    # Recursively synthesize children first
    for child in node.children:
        synthesize_answers(child)

    # Combine child answers
    child_context = "\n".join([f"Q: {c.query}\nA: {c.answer}" for c in node.children])

    # Generate synthesized answer
    node.answer = llm.generate(f"Synthesize from:\n{child_context}")
```

### 4. Final Answer Generation

```python
# Collect all top-level answers
final_context = "\n".join([
    f"Q: {child.query}\nA: {child.answer}"
    for child in root.children
])

final_answer = llm.generate(f"Answer '{question}' using:\n{final_context}")
```

## Graph Structure Output

### Format

```json
{
  "nodes": [
    {
      "id": "abc123",
      "query": "Who was Yellow Tiger?",
      "parent_id": "root_id",
      "depth": 1,
      "answer": "Zhang Xianzhong",
      "reasoning": "Document Sichuan states...",
      "cited_from": "Sichuan",
      "is_leaf": true,
      "failed": false,
      "num_retrieved_docs": 3,
      "children_ids": []
    }
  ],
  "edges": [
    {
      "from": "root_id",
      "to": "abc123",
      "type": "decomposition"
    }
  ],
  "metrics": {
    "total_nodes": 5,
    "leaf_nodes": 4,
    "failed_nodes": 0,
    "max_depth": 2,
    "total_edges": 4
  }
}
```

## Visualization

### 1. Text Tree (ASCII)

```
================================================================================
QUERY DECOMPOSITION GRAPH
================================================================================
Root: Who was ordered to force a Tibetan assault...

├── ✓ Who was Yellow Tiger?
│      → Zhang Xianzhong, a peasant rebel leader from Yan'an...
├── ✓ What region did Yellow Tiger conquer in the mid-17th century?
│      → Sichuan
└── ⊕ Who ordered a Tibetan assault into that region?
    ├── ✓ Who controlled Sichuan after Yellow Tiger?
    │      → Qing Dynasty
    └── ✓ Who ordered military actions?
           → Ming general Qu Neng

================================================================================
METRICS
================================================================================
total_nodes: 6
leaf_nodes: 4
failed_nodes: 0
max_depth: 2
total_edges: 5
```

### 2. Mermaid Diagram

```mermaid
graph TD
    root["Who was ordered to force..."]
    node1["Who was Yellow Tiger? ✓"]
    node2["What region did he conquer? ✓"]
    node3{"Who ordered assault?"}
    node3_1["Who controlled Sichuan? ✓"]
    node3_2["Who ordered military actions? ✓"]

    root --> node1
    root --> node2
    root --> node3
    node3 --> node3_1
    node3 --> node3_2

    style node1 fill:#ccffcc
    style node2 fill:#ccffcc
    style node3 fill:#cce5ff
    style node3_1 fill:#ccffcc
    style node3_2 fill:#ccffcc
```

### 3. JSON Structure

Full graph saved as `graph_structure.json` for programmatic analysis.

## Usage

### Basic Usage

```python
from adaptive_rag import AdaptiveRAG

# Create RAG system
documents = [
    {'id': 'doc1', 'text': 'Python was created by Guido van Rossum...'},
    {'id': 'doc2', 'text': 'Guido joined Dropbox in 2013...'}
]

rag = AdaptiveRAG(
    documents,
    max_tokens=2000,
    top_k=3,
    decompose_temp=0.7,
    answer_temp=0.3
)

# Answer question
question = "Where did the creator of Python work after leaving Google?"
final_answer, graph_structure, reasoning, decomposition = rag.answer_question(
    question,
    max_replans=3,
    strategy='dfs'  # or 'bfs'
)

print(f"Answer: {final_answer}")
```

### Visualization

```python
# Generate visualizations
text_tree = rag.visualize_graph(graph_structure, format='text')
print(text_tree)

# Save as file
rag.visualize_graph(
    graph_structure,
    output_path='graph_tree.txt',
    format='text'
)

# Mermaid diagram for documentation
rag.visualize_graph(
    graph_structure,
    output_path='graph.md',
    format='mermaid'
)

# JSON for analysis
rag.visualize_graph(
    graph_structure,
    output_path='graph.json',
    format='json'
)
```

### Running on MuSiQue Dataset

```bash
cd /Users/aehus/ATMRI/CAG
python run_adaptive_musique.py
```

**Configuration:**
```python
DATASET_PATH = "/Users/aehus/ATMRI/CAG/musique/musique_train_100.json"
OUTPUT_FOLDER = "/Users/aehus/ATMRI/CAG/results"
NUM_EXAMPLES = 5  # or None for all
```

**Output Structure:**
```
results/run_20251022_HHMMSS/
├── sample_001.json
├── sample_001_visualizations/
│   ├── graph_tree.txt
│   ├── graph_mermaid.md
│   └── graph_structure.json
├── sample_002.json
├── sample_002_visualizations/
│   └── ...
└── summary.json
```

## Advantages Over Linear Approach

### 1. Transparency
- **Linear:** Black-box reasoning chain
- **Graph:** Full decomposition tree visible

### 2. Flexibility
- **Linear:** Fixed sequence of queries
- **Graph:** Dynamic decomposition at any level

### 3. Partial Success
- **Linear:** One failed query blocks entire chain
- **Graph:** Failed nodes marked, others still contribute

### 4. Reusability
- **Linear:** Cannot reuse sub-answers
- **Graph:** Sibling nodes can reference each other

### 5. Debugging
- **Linear:** Hard to trace where reasoning went wrong
- **Graph:** Visualize exactly which node failed and why

## Metrics and Analysis

### Graph Metrics

```python
metrics = graph_structure['metrics']

# Complexity
total_nodes = metrics['total_nodes']
max_depth = metrics['max_depth']

# Success Rate
leaf_nodes = metrics['leaf_nodes']
failed_nodes = metrics['failed_nodes']
success_rate = (leaf_nodes - failed_nodes) / leaf_nodes

# Branching Factor
avg_branching = total_edges / (total_nodes - leaf_nodes)
```

### Per-Sample Analysis

```python
# Extract all leaf answers
leaf_answers = [n for n in graph_structure['nodes'] if n['is_leaf']]

# Citations
citations = [n['cited_from'] for n in leaf_answers if n['cited_from']]

# Failed queries
failed_queries = [n['query'] for n in leaf_answers if n['failed']]
```

## Best Practices

### 1. Choose Strategy Based on Question Type

**Use DFS for:**
- Sequential reasoning (answer A needed for B)
- Deep decomposition needed
- Complex multi-hop questions

**Use BFS for:**
- Parallel independent sub-questions
- Balanced exploration
- Time-constrained scenarios

### 2. Set Appropriate Parameters

```python
rag = AdaptiveRAG(
    documents,
    max_tokens=2000,      # Higher for complex reasoning
    top_k=3,              # 3-5 for most cases
    decompose_temp=0.7,   # Higher for creative decomposition
    answer_temp=0.3       # Lower for factual answers
)

# max_replans: 3 for balanced, 1 for speed, 5 for thoroughness
```

### 3. Monitor Graph Depth

```python
if graph_structure['metrics']['max_depth'] > 5:
    print("⚠ Very deep graph - question may be too complex")
```

### 4. Handle Failed Nodes

```python
failed_count = graph_structure['metrics']['failed_nodes']
if failed_count > 0:
    print(f"⚠ {failed_count} nodes failed - check document coverage")
```

## Troubleshooting

### Issue 1: Too Many Nodes

**Symptom:** Graph explodes with hundreds of nodes

**Cause:** LLM over-decomposing simple queries

**Fix:** Adjust prompt in `simple_rag.py`:
```python
"Only decompose if the question CANNOT be answered from a single document"
```

### Issue 2: Infinite Depth

**Symptom:** max_depth > 10

**Cause:** Circular decomposition (query generates itself as child)

**Fix:** Add depth limit in `_attempt_answer`:
```python
if node.depth > 5:
    # Force answer attempt, don't allow further decomposition
```

### Issue 3: All Nodes Failing

**Symptom:** `failed_nodes == leaf_nodes`

**Cause:** Documents don't contain relevant information

**Fix:** Check document retrieval, increase `top_k`, or verify dataset

### Issue 4: Synthesis Errors

**Symptom:** Non-leaf nodes have poor answers

**Cause:** LLM struggling to combine child answers

**Fix:** Improve synthesis prompt in `_synthesize_answers`:
```python
"Combine these answers concisely, preserving key facts..."
```

## Performance

### Expected Metrics

**Small Graphs (2-4 nodes):**
- Time: 10-20 seconds
- Depth: 1-2
- Success Rate: >90%

**Medium Graphs (5-10 nodes):**
- Time: 20-40 seconds
- Depth: 2-3
- Success Rate: >80%

**Large Graphs (10+ nodes):**
- Time: 40-60+ seconds
- Depth: 3-5
- Success Rate: >70%

## Future Enhancements

1. **Parallel Processing:** Process sibling nodes in parallel
2. **Graph Pruning:** Remove redundant sub-trees
3. **Caching:** Reuse answers for identical queries
4. **Confidence Scores:** Add confidence to each node
5. **Interactive Mode:** Let users guide decomposition

## Summary

The graph-based approach provides:
- ✅ Full visibility into reasoning
- ✅ Flexible multi-level decomposition
- ✅ Robust partial success handling
- ✅ Rich visualization options
- ✅ Powerful analysis capabilities

Perfect for complex multi-hop QA where transparency and flexibility are crucial!
