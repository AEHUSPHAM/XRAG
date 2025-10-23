# Adaptive RAG Integration with ChainRAG

This integration combines **ChainRAG's sentence graph** with **Adaptive RAG's tree-based query decomposition** for enhanced multi-hop question answering.

## What's New

- **ChainAdaptiveRAG**: Bridge class that uses sentence graphs for document retrieval
- **Two methods available**: Original ChainRAG + New Adaptive RAG
- **Graph visualizations**: See the full reasoning tree for each question
- **Switch with CLI flag**: No code changes needed

---

## Quick Start

### Option 1: Original ChainRAG (Default)

```bash
cd ChainRAG
python retrieval.py --dataset musique
```

### Option 2: Adaptive RAG with Sentence Graph

```bash
cd ChainRAG
python retrieval.py --method adaptive --dataset musique
```

### Option 3: Adaptive RAG with BFS Strategy

```bash
cd ChainRAG
python retrieval.py --method adaptive --strategy bfs --dataset musique
```

---

## Command Line Arguments

| Argument | Choices | Default | Description |
|----------|---------|---------|-------------|
| `--dataset` | musique, hotpotqa, 2wikimqa | musique | Dataset to use |
| `--method` | chain, adaptive | chain | RAG method |
| `--strategy` | dfs, bfs | dfs | Adaptive RAG traversal (DFS or BFS) |
| `--max_replans` | int | 3 | Max replanning attempts per node |
| `--no_cache` | flag | False | Disable embedding cache |

---

## Output Structure

### Original ChainRAG Output

```
processed_data/
└── musique/
    └── results.jsonl
```

### Adaptive RAG Output

```
processed_data/
└── musique/
    └── adaptive/
        ├── results.jsonl
        ├── question_0_viz/
        │   ├── tree.txt          # ASCII tree visualization
        │   ├── graph.json        # Full graph structure
        │   └── graph.md          # Mermaid diagram
        ├── question_1_viz/
        └── ...
```

---

## Result Format

### ChainRAG Results

```json
{
  "question_id": 0,
  "question": "Who was ordered to...",
  "expected_answer": "...",
  "answer_with_subquestions": "...",
  "answer_without_subquestions": "...",
  "sub_questions": ["sub-q1", "sub-q2"],
  "total_context_words": 150,
  "llm_calls": 8,
  "processing_time": 12.34
}
```

### Adaptive RAG Results

```json
{
  "question_id": 0,
  "question": "Who was ordered to...",
  "expected_answer": "...",
  "final_answer": "...",
  "reasoning": "Synthesis of sub-answers...",
  "initial_decomposition": ["sub-q1", "sub-q2"],
  "graph_metrics": {
    "total_nodes": 5,
    "leaf_nodes": 4,
    "failed_nodes": 0,
    "dependent_nodes": 2,
    "max_depth": 2,
    "total_edges": 4
  },
  "graph_nodes": [...],
  "graph_edges": [...],
  "processing_time": 15.67,
  "strategy": "dfs"
}
```

---

## How It Works

### ChainAdaptiveRAG Architecture

1. **Sentence Graph Construction** (from ChainRAG)
   - Split document into sentences
   - Extract entities with spaCy
   - Build graph with 3 edge types:
     - Similarity edges (embedding-based)
     - Position edges (nearby sentences)
     - Entity edges (shared important entities)

2. **Query Decomposition Tree** (from Adaptive RAG)
   - Decompose question into sub-queries
   - Create tree structure with dependencies
   - Support for placeholder resolution (e.g., `[the conquered region]`)

3. **Graph-Enhanced Retrieval** (Combined)
   - Initial retrieval: Top-k by embedding similarity
   - Expansion: 1-hop neighbors from sentence graph
   - Combined context for comprehensive coverage

4. **Answer Synthesis** (from Adaptive RAG)
   - Bottom-up synthesis from leaf nodes
   - Track dependencies between nodes
   - Generate final answer with reasoning

---

## Key Differences

| Feature | ChainRAG | Adaptive RAG |
|---------|----------|--------------|
| **Decomposition** | Linear (single level) | Tree (multi-level) |
| **Retrieval** | Graph neighbors only | Embeddings + graph neighbors |
| **Dependencies** | Implicit (sequential) | Explicit (placeholders) |
| **Retry Logic** | Context expansion | Re-decomposition |
| **Output** | Two answer versions | Graph + reasoning trace |
| **Visualization** | None | Tree + Mermaid diagram |

---

## Visualization Examples

### ASCII Tree (tree.txt)

```
Root: Who was ordered to force assault into the region conquered by Yellow Tiger?

├── ✓ Which region did Yellow Tiger conquer?
│      → Sichuan (from sent_42)
└── ✓ Who was ordered to force assault into Sichuan?
       → Ming general Qu Neng (from sent_67)

================================================================================
METRICS
================================================================================
total_nodes: 3
leaf_nodes: 2
failed_nodes: 0
max_depth: 1
```

### Mermaid Diagram (graph.md)

```mermaid
graph TD
    root["Original question"]
    node1["Which region did Yellow Tiger conquer? ✓"]
    node2["Who was ordered to force assault into [region]? ✓"]

    root --> node1
    root --> node2
    node1 -.->|uses answer| node2

    style node1 fill:#ccffcc
    style node2 fill:#ccffcc
```

---

## Files Modified

### New Files
- `ChainRAG/adaptive_retrieval.py` - Bridge class

### Modified Files
- `ChainRAG/retrieval.py` - Added `adaptive_chain_rag()` function + CLI args

### Unchanged Files
- `ChainRAG/LLM.py` - Already uses Gemini
- `ChainRAG/sentence_graph.py` - Reused as-is
- `ChainRAG/utils.py` - Reused as-is
- `adaptive_rag.py` - Imported, not modified
- `simple_rag.py` - Imported, not modified

---

## Example Usage

### Run on 10 questions with DFS

```bash
python retrieval.py --method adaptive --dataset musique --strategy dfs
```

### Run with BFS and more replans

```bash
python retrieval.py --method adaptive --strategy bfs --max_replans 5
```

### Disable cache

```bash
python retrieval.py --method adaptive --no_cache
```

---

## Troubleshooting

### Error: "Module not found: adaptive_retrieval"

**Solution**: Make sure you're running from the `ChainRAG/` directory:
```bash
cd ChainRAG
python retrieval.py --method adaptive
```

### Error: "GEMINI_API_KEY not found"

**Solution**: Set your API key in one of:
1. `.env` file: `GEMINI_API_KEY=your_key_here`
2. Environment variable: `export GEMINI_API_KEY=your_key_here`
3. `retrieval.py` line 26: `API_KEY = "your_key_here"`

### Slow performance

**Solution**:
- Use cache: Remove `--no_cache` flag
- Reduce max_replans: `--max_replans 2`
- Use DFS instead of BFS: `--strategy dfs`

---

## Benefits of Integration

✅ **Best of both worlds**: Sentence graph + adaptive tree
✅ **Zero risk**: Original ChainRAG unchanged
✅ **Easy comparison**: Run both methods on same data
✅ **Full visualization**: See reasoning process
✅ **Same infrastructure**: Reuses embeddings/cache
✅ **Flexible**: Switch with CLI flag

---

## Next Steps

1. **Compare results**: Run both methods and compare outputs
2. **Analyze graphs**: Check visualization files to understand reasoning
3. **Tune parameters**: Experiment with `--max_replans` and `--strategy`
4. **Extend**: Add custom decomposition strategies or retrieval methods

---

## Support

For issues or questions about the integration, check:
- This README
- `ChainRAG/adaptive_retrieval.py` - Bridge class implementation
- Original Adaptive RAG docs in `GRAPH_RAG_GUIDE.md`
