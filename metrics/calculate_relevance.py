"""
Calculate P_rel (Relevance) metric from RAG results.
Uses BGE-M3 colbert scores between queries and retrieved documents.
"""

import json
import numpy as np
from FlagEmbedding import BGEM3FlagModel
import warnings

warnings.filterwarnings("ignore")

print("Loading BGE-M3 model...")
embedding_model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
print("Model loaded.\n")


def calculate_relevance(query, retrieved_docs):
    """
    Calculate relevance score for a query and its retrieved documents.

    Args:
        query: The search query string
        retrieved_docs: List of dicts with 'text' key

    Returns:
        float: Average colbert score across all retrieved documents
    """
    p_rel_scores = []
    for doc in retrieved_docs:
        score = embedding_model.compute_score([[query, doc['text']]])
        p_rel_scores.append(score['colbert'][0])

    return np.mean(p_rel_scores)


def calculate_relevance_from_results(results_path, output_path=None):
    """
    Calculate relevance metrics from saved RAG results.

    Args:
        results_path: Path to rag_results.json
        output_path: Optional path to save results (default: relevance_results.json)
    """
    # Load RAG results
    print(f"Loading results from {results_path}...")
    with open(results_path, 'r') as f:
        results = json.load(f)

    print(f"Loaded {len(results)} examples.\n")

    # Calculate relevance for each hop in each example
    for i, example in enumerate(results):
        print(f"Processing example {i+1}/{len(results)}: {example['question'][:80]}...")

        hops = example.get('hops', [])
        relevance_scores = []

        for hop in hops:
            hop_num = hop['hop']
            query = hop.get('query_for_relevance', hop['subquestion'])
            retrieved_docs = hop['retrieved_docs']

            p_rel = calculate_relevance(query, retrieved_docs)
            relevance_scores.append(float(p_rel))

            print(f"  Hop {hop_num} - P_rel: {p_rel:.4f}")

            # Add to hop_metrics if it exists, otherwise create it
            if 'hop_metrics' not in example:
                example['hop_metrics'] = []

            # Update or create hop metric entry
            if len(example['hop_metrics']) >= hop_num:
                example['hop_metrics'][hop_num - 1]['p_rel'] = float(p_rel)
            else:
                example['hop_metrics'].append({
                    'hop': hop_num,
                    'p_rel': float(p_rel)
                })

        # Store average relevance for the example
        example['avg_relevance'] = float(np.mean(relevance_scores)) if relevance_scores else 0.0
        print(f"  Average relevance: {example['avg_relevance']:.4f}\n")

    # Calculate overall statistics
    avg_relevance = np.mean([r['avg_relevance'] for r in results])
    print(f"\n{'='*60}")
    print(f"Overall Average Relevance: {avg_relevance:.4f}")
    print(f"{'='*60}\n")

    # Save updated results
    if output_path is None:
        output_path = 'relevance_results.json'

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {output_path}")

    return results


if __name__ == "__main__":
    import sys

    # Default to rag_results.json if no argument provided
    results_path = sys.argv[1] if len(sys.argv) > 1 else 'rag_results.json'
    output_path = sys.argv[2] if len(sys.argv) > 2 else 'relevance_results.json'

    calculate_relevance_from_results(results_path, output_path)
