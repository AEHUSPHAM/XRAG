"""
Calculate combined GCT (Grounded Causal Tracing) scores from individual metric results.
Can work with results that already have all three metrics (p_rel, p_entail, faithfulness_impact).
"""

import json
import numpy as np


def calculate_gct_scores(results_path, output_path=None):
    """
    Calculate GCT scores from results that contain individual metrics.

    Args:
        results_path: Path to JSON file with hop_metrics containing p_rel, p_entail, faithfulness_impact
        output_path: Optional path to save results (default: gct_results.json)
    """
    # Load results
    print(f"Loading results from {results_path}...")
    with open(results_path, 'r') as f:
        results = json.load(f)

    print(f"Loaded {len(results)} examples.\n")

    # Calculate GCT scores
    all_gct_scores = []

    for i, example in enumerate(results):
        print(f"Processing example {i+1}/{len(results)}: {example['question'][:80]}...")

        hop_metrics = example.get('hop_metrics', [])

        if not hop_metrics:
            print("  WARNING: No hop_metrics found, skipping...")
            example['gct_score'] = 0.0
            continue

        link_scores = []

        for hop_metric in hop_metrics:
            hop_num = hop_metric.get('hop', '?')

            # Check if all required metrics are present
            p_rel = hop_metric.get('p_rel')
            p_entail = hop_metric.get('p_entail')
            faithfulness = hop_metric.get('faithfulness_impact')

            if p_rel is None or p_entail is None or faithfulness is None:
                print(f"  WARNING: Hop {hop_num} missing metrics (p_rel={p_rel}, "
                      f"p_entail={p_entail}, faithfulness={faithfulness})")
                continue

            # Calculate link score
            link_score = p_rel * p_entail * faithfulness
            link_scores.append(link_score)

            # Update hop metric with link score
            hop_metric['link_score'] = float(link_score)

            print(f"  Hop {hop_num}: p_rel={p_rel:.4f}, p_entail={p_entail:.4f}, "
                  f"faithfulness={faithfulness:.4f} -> link_score={link_score:.4f}")

        # Calculate final GCT score (geometric mean of link scores)
        if link_scores:
            gct_score = np.power(np.prod(link_scores), 1.0 / len(link_scores))
        else:
            gct_score = 0.0

        example['gct_score'] = float(gct_score)
        all_gct_scores.append(gct_score)

        print(f"  GCT Score: {gct_score:.4f}\n")

    # Calculate overall statistics
    if all_gct_scores:
        avg_gct = np.mean(all_gct_scores)
        median_gct = np.median(all_gct_scores)
        std_gct = np.std(all_gct_scores)

        print(f"\n{'='*60}")
        print(f"Overall Statistics:")
        print(f"  Average GCT Score: {avg_gct:.4f}")
        print(f"  Median GCT Score:  {median_gct:.4f}")
        print(f"  Std Dev GCT Score: {std_gct:.4f}")
        print(f"  Min GCT Score:     {min(all_gct_scores):.4f}")
        print(f"  Max GCT Score:     {max(all_gct_scores):.4f}")
        print(f"{'='*60}\n")

        # Add summary to results
        summary = {
            'num_examples': len(results),
            'avg_gct_score': float(avg_gct),
            'median_gct_score': float(median_gct),
            'std_gct_score': float(std_gct),
            'min_gct_score': float(min(all_gct_scores)),
            'max_gct_score': float(max(all_gct_scores))
        }
    else:
        print("WARNING: No valid GCT scores calculated")
        summary = {'num_examples': len(results), 'avg_gct_score': 0.0}

    # Save updated results
    if output_path is None:
        output_path = 'gct_results.json'

    output_data = {
        'summary': summary,
        'results': results
    }

    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"Results saved to {output_path}")

    return output_data


def calculate_gct_from_separate_files(relevance_path, entailment_path, faithfulness_path, output_path=None):
    """
    Merge results from separate metric files and calculate GCT scores.

    Args:
        relevance_path: Path to relevance_results.json
        entailment_path: Path to entailment_results.json
        faithfulness_path: Path to faithfulness_results.json
        output_path: Optional path to save combined results
    """
    print("Loading separate metric files...")

    # Load all three result files
    with open(relevance_path, 'r') as f:
        rel_results = json.load(f)

    with open(entailment_path, 'r') as f:
        ent_results = json.load(f)

    with open(faithfulness_path, 'r') as f:
        faith_results = json.load(f)

    print(f"Loaded {len(rel_results)} examples from each file.\n")

    # Merge metrics into single structure
    merged_results = []

    for i in range(len(rel_results)):
        example = rel_results[i].copy()

        # Merge hop_metrics from all three sources
        for hop_idx in range(len(example.get('hop_metrics', []))):
            if hop_idx < len(ent_results[i].get('hop_metrics', [])):
                example['hop_metrics'][hop_idx].update(
                    ent_results[i]['hop_metrics'][hop_idx]
                )
            if hop_idx < len(faith_results[i].get('hop_metrics', [])):
                example['hop_metrics'][hop_idx].update(
                    faith_results[i]['hop_metrics'][hop_idx]
                )

        merged_results.append(example)

    # Save merged results temporarily
    temp_path = 'merged_metrics.json'
    with open(temp_path, 'w') as f:
        json.dump(merged_results, f, indent=2)

    print(f"Merged metrics saved to {temp_path}\n")

    # Calculate GCT scores on merged data
    return calculate_gct_scores(temp_path, output_path)


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 4:
        # Mode: Merge from three separate files
        print("Mode: Merging from separate metric files\n")
        relevance_path = sys.argv[1]
        entailment_path = sys.argv[2]
        faithfulness_path = sys.argv[3]
        output_path = sys.argv[4] if len(sys.argv) > 4 else 'gct_results.json'

        calculate_gct_from_separate_files(
            relevance_path,
            entailment_path,
            faithfulness_path,
            output_path
        )
    else:
        # Mode: Calculate from single file with all metrics
        print("Mode: Calculating GCT from single file with all metrics\n")
        results_path = sys.argv[1] if len(sys.argv) > 1 else 'rag_results.json'
        output_path = sys.argv[2] if len(sys.argv) > 2 else 'gct_results.json'

        calculate_gct_scores(results_path, output_path)
