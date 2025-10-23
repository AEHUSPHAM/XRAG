# RAG Metrics Calculation

Separate scripts for calculating GCT (Grounded Causal Tracing) metrics from RAG results.

## Files

- **`calculate_relevance.py`** - Calculates P_rel (relevance) using BGE-M3 colbert scores
- **`calculate_entailment.py`** - Calculates P_entail using NLI model
- **`calculate_faithfulness.py`** - Calculates faithfulness impact via counterfactual
- **`calculate_gct.py`** - Combines metrics to calculate final GCT scores

## Usage

### Option 1: Calculate Each Metric Separately

```bash
# 1. Calculate relevance
python calculate_relevance.py rag_results.json relevance_results.json

# 2. Calculate entailment
python calculate_entailment.py rag_results.json entailment_results.json

# 3. Calculate faithfulness
python calculate_faithfulness.py rag_results.json faithfulness_results.json

# 4. Combine all metrics and calculate GCT scores
python calculate_gct.py relevance_results.json entailment_results.json faithfulness_results.json gct_results.json
```

### Option 2: Calculate GCT from Already-Combined Metrics

If you have a single file with all metrics already calculated:

```bash
python calculate_gct.py combined_metrics.json gct_results.json
```

## Input Format

The scripts expect `rag_results.json` with this structure:

```json
[
  {
    "question": "What is...",
    "predicted_answer": "...",
    "hops": [
      {
        "hop": 1,
        "subquestion": "...",
        "query_for_relevance": "...",
        "retrieved_docs": [
          {"text": "...", "id": "..."}
        ],
        "answer": "..."
      }
    ]
  }
]
```

## Output

Each script adds its metrics to the results:

- **Relevance**: Adds `p_rel` to each hop
- **Entailment**: Adds `p_entail`, `nli_neutral`, `nli_contradiction` to each hop
- **Faithfulness**: Adds `faithfulness_impact`, `similarity_to_placebo`, `placebo_answer` to each hop
- **GCT**: Adds `link_score` to each hop and `gct_score` to each example

Final `gct_results.json` structure:

```json
{
  "summary": {
    "num_examples": 5,
    "avg_gct_score": 0.1234,
    "median_gct_score": 0.1200,
    "std_gct_score": 0.0450,
    "min_gct_score": 0.0800,
    "max_gct_score": 0.2100
  },
  "results": [...]
}
```

## Metrics Explained

### P_rel (Relevance)
- Measures how relevant retrieved documents are to the query
- Uses BGE-M3 colbert scores
- Range: 0-1 (higher = more relevant)

### P_entail (Entailment)
- Measures if documents logically support the answer
- Uses NLI model (DeBERTa-v3-base-mnli)
- Range: 0-1 (higher = stronger entailment)

### Faithfulness Impact
- Measures answer dependence on actual documents
- Compares to placebo document answer
- Formula: `1 - cosine_similarity(original, placebo)`
- Range: 0-1 (higher = more faithful)

### Link Score
- Per-hop quality: `p_rel × p_entail × faithfulness_impact`

### GCT Score
- Overall quality: geometric mean of all link scores
- Formula: `(∏ link_scores)^(1/n)`

## Requirements

```bash
pip install transformers torch FlagEmbedding numpy
```

For faithfulness calculation, you also need the LLM provider from `llm_provider.py`.
