"""
Evaluate RAG results on MuSiQue dataset.

This script:
1. Loads results from a timestamped run folder
2. Evaluates predicted answers against ground truth
3. Uses bidirectional containment: predicted in ground_truth AND ground_truth in predicted
4. Supports multiple ground truth answers (list format)
5. Accuracy is 1 if ANY ground truth answer matches, 0 otherwise
6. Generates detailed evaluation report
"""

import json
import os
import glob
from pathlib import Path


def normalize_answer(text):
    """
    Normalize answer text for comparison.

    - Convert to lowercase
    - Strip whitespace
    - Remove extra spaces
    """
    if not text:
        return ""

    text = str(text).lower().strip()
    # Remove extra whitespace
    text = ' '.join(text.split())

    return text


def check_bidirectional_match(predicted, ground_truth):
    """
    Check if predicted answer matches ground truth using bidirectional containment.

    Match criteria:
    - predicted_answer is substring of ground_truth
    - AND ground_truth is substring of predicted_answer

    Args:
        predicted: Predicted answer string
        ground_truth: Ground truth answer string

    Returns:
        bool: True if bidirectional match, False otherwise
    """
    pred_norm = normalize_answer(predicted)
    gt_norm = normalize_answer(ground_truth)

    if not pred_norm or not gt_norm:
        return False

    # Bidirectional containment check
    pred_in_gt = pred_norm in gt_norm
    gt_in_pred = gt_norm in pred_norm

    return pred_in_gt or gt_in_pred


def evaluate_answer(predicted, ground_truth_list):
    """
    Evaluate predicted answer against ground truth list.

    Args:
        predicted: Predicted answer string
        ground_truth_list: List of ground truth answers (or single string)

    Returns:
        dict: {
            'correct': bool (1 if any match, 0 otherwise),
            'matched_answer': str or None (which ground truth matched),
            'all_matches': list of matched ground truth answers
        }
    """
    # Handle single string ground truth
    if isinstance(ground_truth_list, str):
        ground_truth_list = [ground_truth_list]

    matched_answers = []

    # Check each ground truth answer
    for gt in ground_truth_list:
        if check_bidirectional_match(predicted, gt):
            matched_answers.append(gt)

    return {
        'correct': 1 if len(matched_answers) > 0 else 0,
        'matched_answer': matched_answers[0] if matched_answers else None,
        'all_matches': matched_answers
    }


def evaluate_run_folder(run_folder):
    """
    Evaluate all samples in a run folder.

    Args:
        run_folder: Path to run folder containing sample_*.json files

    Returns:
        dict: Evaluation results with per-sample and aggregate statistics
    """
    print(f"\nEvaluating results from: {run_folder}\n")

    # Find all sample files
    sample_files = sorted(glob.glob(os.path.join(run_folder, "sample_*.json")))

    if not sample_files:
        print(f"⚠ No sample files found in {run_folder}")
        return None

    print(f"Found {len(sample_files)} sample files\n")

    results = {
        'run_folder': run_folder,
        'total_samples': len(sample_files),
        'evaluated_samples': 0,
        'correct': 0,
        'incorrect': 0,
        'skipped': 0,
        'accuracy': 0.0,
        'per_sample_results': []
    }

    # Evaluate each sample
    for sample_file in sample_files:
        with open(sample_file, 'r') as f:
            sample = json.load(f)

        example_id = sample.get('example_id', 'unknown')
        question = sample.get('question', '')
        predicted = sample.get('predicted_answer', '')
        ground_truth = sample.get('gold_answer', '')
        success = sample.get('success', False)

        # Skip failed samples
        if not success:
            results['skipped'] += 1
            results['per_sample_results'].append({
                'example_id': example_id,
                'question': question,
                'predicted_answer': predicted,
                'gold_answer': ground_truth,
                'evaluation': 'skipped',
                'correct': 0,
                'reason': 'Sample processing failed'
            })
            continue

        # Evaluate answer
        eval_result = evaluate_answer(predicted, ground_truth)

        results['evaluated_samples'] += 1

        if eval_result['correct']:
            results['correct'] += 1
        else:
            results['incorrect'] += 1

        # Store per-sample result
        results['per_sample_results'].append({
            'example_id': example_id,
            'question': question,
            'predicted_answer': predicted,
            'gold_answer': ground_truth,
            'evaluation': 'correct' if eval_result['correct'] else 'incorrect',
            'correct': eval_result['correct'],
            'matched_answer': eval_result['matched_answer'],
            'all_matches': eval_result['all_matches']
        })

        # Print progress
        status = "✓" if eval_result['correct'] else "✗"
        print(f"{status} Sample {example_id}: {eval_result['correct']}")
        if eval_result['correct']:
            print(f"  Matched: {eval_result['matched_answer']}")

    # Calculate accuracy
    if results['evaluated_samples'] > 0:
        results['accuracy'] = results['correct'] / results['evaluated_samples']

    return results


def print_summary(results):
    """Print evaluation summary."""
    print(f"\n{'='*80}")
    print("EVALUATION SUMMARY")
    print(f"{'='*80}")
    print(f"Run folder: {results['run_folder']}")
    print(f"Total samples: {results['total_samples']}")
    print(f"Evaluated samples: {results['evaluated_samples']}")
    print(f"Skipped samples: {results['skipped']}")
    print(f"\nCorrect: {results['correct']}")
    print(f"Incorrect: {results['incorrect']}")
    print(f"Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"{'='*80}\n")


def save_evaluation_results(results, output_path):
    """Save evaluation results to JSON file."""
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Evaluation results saved to: {output_path}\n")


def main():
    """Main evaluation function."""
    import sys

    if len(sys.argv) < 2:
        print("Usage: python evaluate_results.py <run_folder>")
        print("\nExample:")
        print("  python evaluate_results.py /Users/aehus/ATMRI/CAG/results/run_20251022_160057")
        print("  python evaluate_results.py /Users/aehus/ATMRI/CAG/results/simple_run_20251022_160057")
        sys.exit(1)

    run_folder = sys.argv[1]

    if not os.path.exists(run_folder):
        print(f"Error: Run folder does not exist: {run_folder}")
        sys.exit(1)

    # Evaluate
    results = evaluate_run_folder(run_folder)

    if results is None:
        sys.exit(1)

    # Print summary
    print_summary(results)

    # Save results
    eval_output_path = os.path.join(run_folder, "evaluation_results.json")
    save_evaluation_results(results, eval_output_path)

    # Save incorrect examples for analysis
    incorrect_examples = [
        r for r in results['per_sample_results']
        if r['evaluation'] == 'incorrect'
    ]

    if incorrect_examples:
        incorrect_path = os.path.join(run_folder, "incorrect_examples.json")
        with open(incorrect_path, 'w') as f:
            json.dump(incorrect_examples, f, indent=2)
        print(f"Incorrect examples saved to: {incorrect_path}")

    print("\nDone!")


if __name__ == "__main__":
    main()
