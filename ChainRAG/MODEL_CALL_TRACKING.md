# Model Call Tracking in Adaptive RAG

This document explains how model API calls are tracked and reported in the Adaptive RAG integration.

## Overview

The system now tracks **all model API calls** made during question answering, including:
- **Gemini LLM calls** (for text generation)
- **BGE-M3 embedding calls** (for semantic retrieval)
- **Number of texts embedded** (batch size tracking)

## Tracked Metrics

### Per Question
Each question result includes a `model_calls` field with:

```json
{
  "model_calls": {
    "gemini_llm_calls": 8,
    "bge_m3_embedding_calls": 3,
    "bge_m3_texts_embedded": 150
  }
}
```

### Aggregate Statistics
The evaluation summary includes:

```
--- Model Call Statistics ---
Total Gemini LLM calls:        576
Avg Gemini LLM calls/question: 8.00
Total BGE-M3 embedding calls:  216
Avg BGE-M3 calls/question:     3.00
Total texts embedded:          10800
Avg texts embedded/question:   150.00
```

## Implementation Details

### 1. Counter System (LLM.py)

```python
# Global counters
_model_call_counters = {
    'gemini_llm_calls': 0,
    'bge_m3_embedding_calls': 0,
    'bge_m3_texts_embedded': 0,
}

# Functions to access/reset counters
def get_model_call_stats()   # Get current counts
def reset_model_call_stats()  # Reset to zero
```

### 2. Tracking Points

**Gemini LLM Calls:**
- Tracked in `custom_llm()` function
- Incremented on every LLM API call
- Includes: question decomposition, answer generation, placeholder resolution, synthesis

**BGE-M3 Embedding Calls:**
- Tracked in `custom_embedding()` function
- Incremented on every embedding API call
- Tracks both call count and batch size

### 3. Workflow Integration (retrieval.py)

```python
# Before processing each question
reset_model_call_stats()

# Process question with Adaptive RAG
final_answer, graph, reasoning, decomp = rag.answer_question(...)

# After processing
model_stats = get_model_call_stats()

# Save with results
output = {
    ...,
    "model_calls": model_stats
}
```

## What Gets Counted

### Gemini LLM Calls Include:

1. **Initial decomposition** (1 call)
   - Breaking down the original question

2. **Placeholder resolution** (1 call per placeholder)
   - Rewriting queries with dependencies

3. **Answer attempts** (1 call per node attempt)
   - Generating structured answers
   - Checking if information is sufficient

4. **Re-decomposition** (1 call per replan)
   - Creating sub-queries when needed

5. **Synthesis** (1 call per non-leaf node)
   - Combining child answers
   - Generating final answer

### BGE-M3 Embedding Calls Include:

1. **Document indexing** (1 call per question)
   - Embedding all sentences from context

2. **Query embeddings** (1 call per retrieval)
   - Embedding each sub-question for retrieval

3. **Batch processing tracked**
   - Total number of texts embedded across all calls

## Usage Examples

### View Stats During Processing

Progress bar shows real-time stats:
```
Adaptive RAG 5/100: Nodes=3, Depth=1, LLM=8, Time=12.34s
```

### Access Stats in Results File

```python
import json

with open('processed_data/musique/adaptive/results.jsonl', 'r') as f:
    for line in f:
        result = json.loads(line)
        if 'model_calls' in result:
            print(f"Q{result['question_id']}: {result['model_calls']}")
```

### Evaluate with Stats

```bash
python evaluate_adaptive.py processed_data/musique/adaptive/results.jsonl

# Output includes:
# --- Model Call Statistics ---
# Total Gemini LLM calls:        576
# Avg Gemini LLM calls/question: 8.00
# ...
```

## Cost Estimation

You can use these metrics to estimate API costs:

```python
# Example pricing (hypothetical)
GEMINI_COST_PER_CALL = 0.001  # $0.001 per call
BGE_M3_COST_PER_1K = 0.0001   # $0.0001 per 1000 texts

# From evaluation results
total_gemini = 576
total_embedded = 10800

gemini_cost = total_gemini * GEMINI_COST_PER_CALL
embedding_cost = (total_embedded / 1000) * BGE_M3_COST_PER_1K

total_cost = gemini_cost + embedding_cost
print(f"Total cost: ${total_cost:.4f}")
```

## Interpreting the Numbers

### Typical Call Patterns

**Simple question (1 level decomposition):**
- Gemini LLM: 4-6 calls
  - 1 decomposition
  - 2-3 answer attempts
  - 1 final synthesis
- BGE-M3: 1-2 calls
  - 1 document indexing
  - 1-2 query embeddings

**Complex question (2+ level decomposition):**
- Gemini LLM: 8-15 calls
  - 1 initial decomposition
  - 2-3 re-decompositions
  - 4-8 answer attempts
  - 2-3 synthesis calls
- BGE-M3: 2-4 calls
  - 1 document indexing
  - 2-4 query embeddings

**Failed/problematic questions:**
- Higher LLM calls due to replanning
- Same embedding calls (cached)

### Optimization Opportunities

**High LLM calls indicate:**
- Complex multi-level decomposition
- Many replanning attempts
- Could reduce `max_replans` parameter

**High embedding calls indicate:**
- Multiple retrieval operations
- Could use better caching
- Could reduce `top_k` parameter

## Files Modified

1. **ChainRAG/LLM.py**
   - Added `_model_call_counters` global
   - Added `get_model_call_stats()` and `reset_model_call_stats()`
   - Instrumented `custom_llm()` and `custom_embedding()`

2. **ChainRAG/retrieval.py**
   - Import tracking functions
   - Reset counters per question
   - Capture stats after processing
   - Include in output JSON

3. **ChainRAG/evaluate_adaptive.py**
   - Aggregate model call statistics
   - Display in evaluation summary
   - Include in evaluation JSON output

## Example Output

### Results File Entry
```json
{
  "question_id": 0,
  "question": "Who plays the wife of...",
  "final_answer": "Maria Bello",
  "model_calls": {
    "gemini_llm_calls": 8,
    "bge_m3_embedding_calls": 3,
    "bge_m3_texts_embedded": 150
  },
  "processing_time": 12.34
}
```

### Evaluation Summary
```
================================================================================
EVALUATION SUMMARY
================================================================================
Total questions:      72
Successfully processed: 72

--- Answer Quality Metrics ---
Exact Match (EM):     0.3333 (33.33%)
F1 Score:             0.3560

--- Model Call Statistics ---
Total Gemini LLM calls:        576
Avg Gemini LLM calls/question: 8.00
Total BGE-M3 embedding calls:  216
Avg BGE-M3 calls/question:     3.00
Total texts embedded:          10800
Avg texts embedded/question:   150.00
================================================================================
```

## Benefits

✅ **Cost tracking**: Know exactly how many API calls you're making
✅ **Performance analysis**: Identify expensive questions
✅ **Optimization**: Find opportunities to reduce calls
✅ **Transparency**: Full visibility into model usage
✅ **Budgeting**: Estimate costs for large-scale runs

## Future Enhancements

Potential additions:
- Token-level tracking (input/output tokens)
- Reranker call tracking
- Cache hit/miss rates
- Per-node call breakdown in graph
- Real-time cost estimation
