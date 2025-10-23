"""
Evaluation script for Adaptive RAG results.

This script evaluates the results from adaptive_chain_rag() which uses a different
output format than the original ChainRAG.
"""

import re
import string
from collections import Counter
import json
import sys
from pathlib import Path


def normalize_answer(s):
    """Normalize answer text for comparison."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth_list):
    """Calculate F1 score between prediction and ground truth list."""
    normalized_prediction = normalize_answer(prediction)

    max_f1 = 0
    max_precision = 0
    max_recall = 0

    for ground_truth in ground_truth_list:
        normalized_ground_truth = normalize_answer(ground_truth)

        if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
            continue
        if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
            continue

        prediction_tokens = normalized_prediction.split()
        ground_truth_tokens = normalized_ground_truth.split()
        common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
        num_same = sum(common.values())

        if num_same == 0:
            continue

        precision = 1.0 * num_same / len(prediction_tokens) if len(prediction_tokens) > 0 else 0
        recall = 1.0 * num_same / len(ground_truth_tokens) if len(ground_truth_tokens) > 0 else 0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        if f1 > max_f1:
            max_f1 = f1
            max_precision = precision
            max_recall = recall

    return max_f1, max_precision, max_recall


def exact_match_score(prediction, ground_truth_list):
    """Check if prediction exactly matches any ground truth."""
    normalized_prediction = normalize_answer(prediction)
    return any(normalize_answer(truth) == normalized_prediction for truth in ground_truth_list)


def evaluate_adaptive_rag(answers_file, output_file=None):
    """
    Evaluate Adaptive RAG results.

    Args:
        answers_file: Path to results.jsonl from adaptive_chain_rag()
        output_file: Path to save evaluation results (optional)

    Returns:
        Dictionary with evaluation metrics
    """
    metrics = {'em': 0, 'f1': 0, 'prec': 0, 'recall': 0}
    results = []
    errors = []
    skipped_count = 0

    print(f"\n{'='*80}")
    print(f"Evaluating Adaptive RAG Results")
    print(f"{'='*80}")
    print(f"Input file: {answers_file}\n")

    try:
        with open(answers_file, 'r', encoding='utf-8') as f:
            content = f.read()

        # Handle pretty-printed JSON (with indentation)
        # Convert to proper JSON array format
        content = content.strip()
        if not content.startswith('['):
            # Add brackets and commas between objects
            content = '[' + content.replace('}\n{', '},\n{') + ']'

        # Parse the JSON array
        answers = json.loads(content)
        total_count = len(answers)
        print(f"Total entries in file: {total_count}")

        for i, answer in enumerate(answers):
            try:

                # Skip error entries
                if 'error' in answer:
                    skipped_count += 1
                    errors.append({
                        'id': i + 1,
                        'question': answer.get('question', 'N/A'),
                        'error': answer['error']
                    })
                    continue

                # Extract fields (Adaptive RAG format)
                prediction = answer.get('final_answer', '').strip('.')
                gold_list = answer.get('expected_answer', [])

                # Ensure gold_list is a list
                if isinstance(gold_list, str):
                    gold_list = [gold_list]

                # Calculate metrics
                em = exact_match_score(prediction, gold_list)
                f1, prec, recall = f1_score(prediction, gold_list)

                metrics['em'] += float(em)
                metrics['f1'] += f1
                metrics['prec'] += prec
                metrics['recall'] += recall

                results.append({
                    'id': i + 1,
                    'question_id': answer.get('question_id', i),
                    'question': answer.get('question', 'N/A'),
                    'gold_answers': gold_list,
                    'prediction': prediction,
                    'exact_match': em,
                    'f1_score': f1,
                    'precision': prec,
                    'recall': recall,
                    'graph_metrics': answer.get('graph_metrics', {}),
                    'model_calls': answer.get('model_calls', {}),
                    'processing_time': answer.get('processing_time', 0)
                })

            except Exception as e:
                print(f"Error processing line {i+1}: {str(e)}")
                skipped_count += 1
                continue

        processed_count = len(results)
        print(f"Successfully processed: {processed_count}")
        print(f"Skipped (errors): {skipped_count}")

        # Calculate averages
        if processed_count > 0:
            for k in metrics.keys():
                metrics[k] = metrics[k] / processed_count

        # Calculate graph statistics
        graph_stats = {
            'avg_total_nodes': 0,
            'avg_leaf_nodes': 0,
            'avg_failed_nodes': 0,
            'avg_max_depth': 0,
            'avg_processing_time': 0
        }

        # Calculate model call statistics
        model_stats = {
            'avg_gemini_llm_calls': 0,
            'avg_bge_m3_embedding_calls': 0,
            'avg_bge_m3_texts_embedded': 0,
            'total_gemini_llm_calls': 0,
            'total_bge_m3_embedding_calls': 0,
            'total_bge_m3_texts_embedded': 0
        }

        if processed_count > 0:
            for result in results:
                gm = result.get('graph_metrics', {})
                graph_stats['avg_total_nodes'] += gm.get('total_nodes', 0)
                graph_stats['avg_leaf_nodes'] += gm.get('leaf_nodes', 0)
                graph_stats['avg_failed_nodes'] += gm.get('failed_nodes', 0)
                graph_stats['avg_max_depth'] += gm.get('max_depth', 0)
                graph_stats['avg_processing_time'] += result.get('processing_time', 0)

                # Track model calls
                mc = result.get('model_calls', {})
                model_stats['total_gemini_llm_calls'] += mc.get('gemini_llm_calls', 0)
                model_stats['total_bge_m3_embedding_calls'] += mc.get('bge_m3_embedding_calls', 0)
                model_stats['total_bge_m3_texts_embedded'] += mc.get('bge_m3_texts_embedded', 0)

            for k in graph_stats.keys():
                graph_stats[k] = graph_stats[k] / processed_count

            model_stats['avg_gemini_llm_calls'] = model_stats['total_gemini_llm_calls'] / processed_count
            model_stats['avg_bge_m3_embedding_calls'] = model_stats['total_bge_m3_embedding_calls'] / processed_count
            model_stats['avg_bge_m3_texts_embedded'] = model_stats['total_bge_m3_texts_embedded'] / processed_count

        # Prepare output
        output_data = {
            'total_questions': total_count,
            'processed_questions': processed_count,
            'skipped_questions': skipped_count,
            'metrics': metrics,
            'graph_statistics': graph_stats,
            'model_call_statistics': model_stats,
            'results': results,
            'errors': errors
        }

        # Print summary
        print(f"\n{'='*80}")
        print(f"EVALUATION SUMMARY")
        print(f"{'='*80}")
        print(f"Total questions:      {total_count}")
        print(f"Successfully processed: {processed_count}")
        print(f"Errors/skipped:       {skipped_count}")
        print(f"\n--- Answer Quality Metrics ---")
        print(f"Exact Match (EM):     {metrics['em']:.4f} ({metrics['em']*100:.2f}%)")
        print(f"F1 Score:             {metrics['f1']:.4f}")
        print(f"Precision:            {metrics['prec']:.4f}")
        print(f"Recall:               {metrics['recall']:.4f}")
        print(f"\n--- Graph Statistics ---")
        print(f"Avg total nodes:      {graph_stats['avg_total_nodes']:.2f}")
        print(f"Avg leaf nodes:       {graph_stats['avg_leaf_nodes']:.2f}")
        print(f"Avg failed nodes:     {graph_stats['avg_failed_nodes']:.2f}")
        print(f"Avg max depth:        {graph_stats['avg_max_depth']:.2f}")
        print(f"Avg processing time:  {graph_stats['avg_processing_time']:.2f}s")
        print(f"\n--- Model Call Statistics ---")
        print(f"Total Gemini LLM calls:        {model_stats['total_gemini_llm_calls']:.0f}")
        print(f"Avg Gemini LLM calls/question: {model_stats['avg_gemini_llm_calls']:.2f}")
        print(f"Total BGE-M3 embedding calls:  {model_stats['total_bge_m3_embedding_calls']:.0f}")
        print(f"Avg BGE-M3 calls/question:     {model_stats['avg_bge_m3_embedding_calls']:.2f}")
        print(f"Total texts embedded:          {model_stats['total_bge_m3_texts_embedded']:.0f}")
        print(f"Avg texts embedded/question:   {model_stats['avg_bge_m3_texts_embedded']:.2f}")
        print(f"{'='*80}\n")

        # Save to file if specified
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=4)
            print(f"Detailed results saved to: {output_file}\n")

        return output_data

    except Exception as e:
        print(f"Error in evaluate_adaptive_rag: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == '__main__':
    # Default paths
    default_input = "processed_data/musique/adaptive/results.jsonl"
    default_output = "evaluation_results_adaptive.json"

    # Parse command line arguments
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    else:
        input_file = default_input

    if len(sys.argv) > 2:
        output_file = sys.argv[2]
    else:
        output_file = default_output

    # Check if input file exists
    if not Path(input_file).exists():
        print(f"Error: Input file not found: {input_file}")
        print(f"\nUsage: python evaluate_adaptive.py [input_file] [output_file]")
        print(f"Example: python evaluate_adaptive.py processed_data/musique/adaptive/results.jsonl eval_results.json")
        sys.exit(1)

    # Run evaluation
    evaluate_adaptive_rag(input_file, output_file)
