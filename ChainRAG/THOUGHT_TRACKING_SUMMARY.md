# Gemini Thought Tracking Implementation

## Overview
Updated the code to capture and save Gemini's internal "thought" process along with the final response text.

## Changes Made

### 1. Updated `llm_provider.py` (GeminiProvider.generate)
**Lines 115-139**: Modified response extraction logic
- Separates `thought` and `text` parts from Gemini response
- Returns dictionary with both when thought is present:
  ```python
  {
    'text': "final answer",
    'thought': "internal reasoning",
    'has_thought': True
  }
  ```
- Returns plain string when no thought (backward compatible)

### 2. Updated `LLM.py` (custom_llm)
**Lines 183-204**: Added response validation
- Handles both dict (with thought) and string responses
- Validates text is not empty
- Returns dict as-is to preserve thought information

### 3. Added Helper Functions to `retrieval_replan.py`
**Lines 51-106**: Three new helper functions

#### `extract_text_from_response(response)`
```python
def extract_text_from_response(response):
    """Extract text from LLM response (handles both string and dict with thought)."""
    if isinstance(response, dict):
        return response.get('text', '')
    return response
```

#### `extract_thought_from_response(response)`
```python
def extract_thought_from_response(response):
    """Extract thought process from LLM response."""
    if isinstance(response, dict) and response.get('has_thought', False):
        return response.get('thought', '')
    return None
```

#### `create_llm_history_entry(entry_type, response, **kwargs)`
```python
def create_llm_history_entry(entry_type, response, **kwargs):
    """Create a standardized LLM history entry with thought tracking."""
    history_entry = {
        "type": entry_type,
        **kwargs
    }

    # Extract text and thought
    if isinstance(response, dict):
        history_entry["response"] = response.get('text', '')
        thought = response.get('thought', '')
        if thought:
            history_entry["thought"] = thought
            history_entry["has_thought"] = True
    else:
        history_entry["response"] = response

    return history_entry
```

### 4. Updated All LLM Call Tracking
Updated the following functions to use helper functions:

1. **Pronoun checking** (lines 417-426)
2. **Pronoun rewriting** (lines 436-445)
3. **Sub-question answering** (lines 233-243)
4. **Final answer with subquestions** (lines 301-309)
5. **Final answer without subquestions** (lines 316-324)
6. **Can answer checking** (lines 710-719)
7. **Replan decision checking** (lines 794-827)
8. **Replan decomposition** (lines 950-959)

## Output Format

### Without Thought (backward compatible)
```json
{
  "type": "sub_question_answer",
  "sub_question": "Who directed the film?",
  "prompt": "...",
  "response": "Christopher Nolan"
}
```

### With Thought (Gemini thinking mode)
```json
{
  "type": "sub_question_answer",
  "sub_question": "Who directed the film?",
  "prompt": "...",
  "response": "Christopher Nolan",
  "thought": "Let me analyze the context... The passage mentions... Therefore...",
  "has_thought": true
}
```

## Benefits

1. **Full Transparency**: Captures Gemini's reasoning process
2. **Debugging**: Understand why certain answers were given
3. **Quality Analysis**: Analyze reasoning quality vs final answers
4. **Backward Compatible**: Works with both thinking and non-thinking modes
5. **Research Value**: Can study LLM reasoning patterns

## Example Usage

When analyzing results, you can now check if the LLM used reasoning:

```python
import json

with open("results.jsonl") as f:
    for line in f:
        result = json.loads(line)
        for call in result.get("llm_call_history", []):
            if call.get("has_thought"):
                print(f"Type: {call['type']}")
                print(f"Thought: {call['thought']}")
                print(f"Response: {call['response']}")
                print("---")
```

## Testing

To verify thought tracking is working:

```bash
# Run with a small sample
python retrieval_replan.py --dataset musique --num_samples 1 --no_cache

# Check the output file for thought fields
cat processed_data/musique/results_*.jsonl | python -m json.tool | grep -A 5 "thought"
```

## Notes

- Gemini 2.5 Flash may not always use thinking mode for simple queries
- Thoughts are internal reasoning and may be verbose
- The `thought` field is only present when Gemini actually generates reasoning
- Empty thoughts are not saved (only when `has_thought=true`)
