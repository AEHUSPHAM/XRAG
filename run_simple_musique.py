"""
Run Simple Decompose & Answer RAG on MuSiQue dataset and save results.

This script:
1. Loads MuSiQue dataset from musique_train_100.json
2. Runs simple_decompose_answer (single decomposition, multi-doc citation) on each example
3. Saves each sample as it runs in a new timestamped folder
"""

import json
import os
import time
import re
from datetime import datetime
from adaptive_rag import AdaptiveRAG


def sanitize_text(text):
    """
    Sanitize text to prevent tokenizer errors.

    Removes or replaces problematic characters that can cause
    tokenizer panics in the Rust backend.
    """
    if not text:
        return text

    # Remove null bytes
    text = text.replace('\x00', '')

    # Remove other control characters except newlines and tabs
    text = re.sub(r'[\x01-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]', '', text)

    # Normalize unicode
    text = text.encode('utf-8', errors='ignore').decode('utf-8', errors='ignore')

    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def load_musique_data(json_path):
    """Load MuSiQue dataset."""
    print(f"Loading dataset from {json_path}...")
    with open(json_path, 'r') as f:
        data = json.load(f)
    print(f"Loaded {len(data)} examples\n")
    return data


def run_simple_rag_on_musique(dataset_path, output_folder, num_examples=None):
    """
    Run Simple Decompose & Answer RAG on MuSiQue dataset.

    Args:
        dataset_path: Path to musique JSON file
        output_folder: Folder to save results (will be created with timestamp)
        num_examples: Number of examples to process (None = all)
    """
    # Load dataset
    examples = load_musique_data(dataset_path)

    if num_examples:
        examples = examples[:num_examples]

    # Create output folder with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_folder = os.path.join(output_folder, f"simple_run_{timestamp}")
    os.makedirs(run_folder, exist_ok=True)

    print(f"Results will be saved to: {run_folder}\n")

    # Results storage
    results = {
        'metadata': {
            'method': 'simple_decompose_answer',
            'dataset': dataset_path,
            'num_examples': len(examples),
            'timestamp': timestamp,
            'output_folder': run_folder
        },
        'examples': []
    }

    # Process each example
    for i, example in enumerate(examples):
        print(f"\n{'='*80}")
        print(f"EXAMPLE {i+1}/{len(examples)}")
        print(f"{'='*80}")

        # Extract question and gold answer
        question = sanitize_text(example.get('question', ''))
        gold_answer = sanitize_text(example.get('answer', ''))

        print(f"Question: {question}")
        print(f"Gold Answer: {gold_answer}\n")

        # Extract documents for this example
        sample_documents = []
        if 'paragraphs' in example:
            for para in example['paragraphs']:
                doc_id = sanitize_text(para.get('title', para.get('idx', f'doc_{len(sample_documents)}')))
                doc_text = sanitize_text(para.get('paragraph_text', ''))
                if doc_text:
                    sample_documents.append({'id': doc_id, 'text': doc_text})

        if not sample_documents:
            print(f"⚠ No documents found for example {i+1}. Skipping...\n")
            continue

        print(f"Documents: {len(sample_documents)}\n")

        # Create RAG system for this example
        rag = AdaptiveRAG(
            sample_documents,
            max_tokens=2000,
            top_k=3,
            decompose_temp=0.7,
            answer_temp=0.3
        )

        # Run simple decompose & answer
        start_time = time.time()
        try:
            final_answer, reasoning_steps, final_reasoning, initial_decomposition = rag.simple_decompose_answer(
                question,
                max_retries=2
            )
            elapsed_time = time.time() - start_time
            success = True
            error = None

        except RuntimeError as e:
            # Catch tokenizer panics (often wrapped as RuntimeError)
            final_answer = ""
            reasoning_steps = []
            final_reasoning = ""
            initial_decomposition = []
            elapsed_time = time.time() - start_time
            success = False
            error_msg = str(e)
            if "tokenizer" in error_msg.lower() or "rust" in error_msg.lower():
                error = f"Tokenizer error (likely special characters in text): {error_msg}"
                print(f"⚠ Tokenizer error in example {i+1}. Skipping...\n")
                print(f"   Error details: {error_msg}\n")
            else:
                error = error_msg
                print(f"⚠ Runtime error processing example {i+1}: {error_msg}\n")

        except Exception as e:
            # Catch all other exceptions
            final_answer = ""
            reasoning_steps = []
            final_reasoning = ""
            initial_decomposition = []
            elapsed_time = time.time() - start_time
            success = False
            error = str(e)
            print(f"⚠ Error processing example {i+1}: {e}\n")

        # Store results
        example_result = {
            'example_id': i + 1,
            'question': question,
            'initial_decomposition': initial_decomposition if success else [],
            'gold_answer': gold_answer,
            'predicted_answer': final_answer,
            'final_answer_reasoning': final_reasoning if success else "",
            'success': success,
            'error': error,
            'num_documents': len(sample_documents),
            'num_reasoning_steps': len(reasoning_steps),
            'elapsed_time_seconds': elapsed_time,
            'reasoning_steps': [
                {
                    'query': step['query'],
                    'resolved_query': step.get('resolved_query'),
                    'dependencies': step.get('dependencies', {}),
                    'answer': step['answer'],
                    'reasoning': step.get('reasoning', 'No reasoning provided'),
                    'cited_from': step['cited_from'],  # List of doc IDs
                    'retrieved_doc_ids': step.get('retrieved_doc_ids', []),
                    'num_retrieved_docs': step.get('num_retrieved_docs', 0),
                    'has_info': step.get('has_info', False)
                }
                for step in reasoning_steps
            ]
        }

        results['examples'].append(example_result)

        # Save individual sample file
        sample_filename = f"sample_{i+1:03d}.json"
        sample_path = os.path.join(run_folder, sample_filename)
        with open(sample_path, 'w') as f:
            json.dump(example_result, f, indent=2)

        print(f"\nPredicted Answer: {final_answer}")
        print(f"Reasoning Steps: {len(reasoning_steps)}")
        print(f"Time: {elapsed_time:.2f}s")
        print(f"Saved to: {sample_filename}")

    # Calculate summary statistics
    successful = [r for r in results['examples'] if r['success']]
    results['summary'] = {
        'total_examples': len(results['examples']),
        'successful': len(successful),
        'failed': len(results['examples']) - len(successful),
        'avg_reasoning_steps': sum(r['num_reasoning_steps'] for r in successful) / len(successful) if successful else 0,
        'avg_time_seconds': sum(r['elapsed_time_seconds'] for r in successful) / len(successful) if successful else 0,
        'total_time_seconds': sum(r['elapsed_time_seconds'] for r in results['examples'])
    }

    # Save summary results
    print(f"\n{'='*80}")
    print("SAVING SUMMARY")
    print(f"{'='*80}")

    summary_path = os.path.join(run_folder, "summary.json")
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Summary saved to: {summary_path}")

    # Print summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"Total examples: {results['summary']['total_examples']}")
    print(f"Successful: {results['summary']['successful']}")
    print(f"Failed: {results['summary']['failed']}")
    print(f"Avg reasoning steps: {results['summary']['avg_reasoning_steps']:.2f}")
    print(f"Avg time per example: {results['summary']['avg_time_seconds']:.2f}s")
    print(f"Total time: {results['summary']['total_time_seconds']:.2f}s")

    return results


if __name__ == "__main__":
    # Configuration
    DATASET_PATH = "/Users/aehus/ATMRI/CAG/musique/musique_train_100.json"
    OUTPUT_FOLDER = "/Users/aehus/ATMRI/CAG/results"
    NUM_EXAMPLES = 100  # Set to None to process all examples, or a number like 10 for testing

    # Run
    print("="*80)
    print("SIMPLE DECOMPOSE & ANSWER RAG ON MUSIQUE DATASET")
    print("="*80)
    print(f"Method: simple_decompose_answer (single decomposition, multi-doc citation)")
    print(f"Dataset: {DATASET_PATH}")
    print(f"Output folder: {OUTPUT_FOLDER}")
    print(f"Examples to process: {'All' if NUM_EXAMPLES is None else NUM_EXAMPLES}")
    print("="*80)

    results = run_simple_rag_on_musique(DATASET_PATH, OUTPUT_FOLDER, NUM_EXAMPLES)

    print("\nDone!")
