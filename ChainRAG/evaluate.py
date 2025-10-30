import re
import string
from collections import Counter
import json
import argparse

def normalize_answer(s):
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
    normalized_prediction = normalize_answer(prediction)
    
    max_f1 = 0
    max_precision = 0
    max_recall = 0
    
    for ground_truth in ground_truth_list:
        normalized_ground_truth = normalize_answer(ground_truth)
        
        ZERO_METRIC = (0, 0, 0)
        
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
            
        precision = 1.0 * num_same / len(prediction_tokens)
        recall = 1.0 * num_same / len(ground_truth_tokens)
        f1 = (2 * precision * recall) / (precision + recall)
        
        if f1 > max_f1:
            max_f1 = f1
            max_precision = precision
            max_recall = recall
    
    return max_f1, max_precision, max_recall

def exact_match_score(prediction, ground_truth_list):
    normalized_prediction = normalize_answer(prediction)
    return any(normalize_answer(truth) in normalized_prediction for truth in ground_truth_list)

def is_cannot_answer(prediction):
    """
    Check if the prediction indicates the model cannot answer.

    Args:
        prediction: The predicted answer string

    Returns:
        bool: True if prediction indicates cannot answer
    """
    normalized = normalize_answer(prediction)

    # Common patterns indicating "cannot answer"
    cannot_answer_patterns = [
        'not enough information',
        'cannot answer',
        'unable to answer',
        'no answer',
        'insufficient information',
        'cannot provide',
        'unable to provide',
        'don\'t have enough',
        'not sufficient',
        'cannot determine',
        'unable to determine',
        'no information',
        'not available',
        'information not provided',
        'context does not provide'
    ]

    return any(pattern in normalized for pattern in cannot_answer_patterns)

def evaluate_answers_subq(answers_file, output_file, num_samples=None):
    """
    Evaluate answers from a JSONL file.

    Args:
        answers_file: Path to input JSONL file with answers
        output_file: Path to output JSON file with evaluation results
        num_samples: Number of samples to evaluate (None for all)
    """
    metrics_with_subq = {'em': 0, 'f1': 0, 'prec': 0, 'recall': 0}
    metrics_without_subq = {'em': 0, 'f1': 0, 'prec': 0, 'recall': 0}

    # Track "cannot answer" predictions
    cannot_answer_stats_with_subq = {
        'total_cannot_answer': 0,           # Total times model said "cannot answer"
        'cannot_answer_with_gold': 0,       # Model said "cannot answer" but there IS a gold answer (incorrect)
        'cannot_answer_without_gold': 0,    # Model said "cannot answer" and no gold answer (correct)
        'answered_correctly': 0,            # Model gave answer and it was correct
        'answered_incorrectly': 0           # Model gave answer but it was wrong
    }

    cannot_answer_stats_without_subq = {
        'total_cannot_answer': 0,
        'cannot_answer_with_gold': 0,
        'cannot_answer_without_gold': 0,
        'answered_correctly': 0,
        'answered_incorrectly': 0
    }

    results = []
    
    try:
        with open(answers_file, 'r', encoding='utf-8') as f:
            content = f.read()
            content = "[" + content.replace("}\n{", "},{") + "]"
            answers = json.loads(content)

        # Limit to num_samples if specified
        if num_samples is not None:
            answers = answers[:num_samples]
            print(f"Evaluating {num_samples} samples from {answers_file}")

        total_count = len(answers)
        
        for i, answer in enumerate(answers):
            try:
                prediction_with_subq = answer['answer_with_subquestions'].strip('.')
                prediction_without_subq = answer['answer_without_subquestions'].strip('.')
                gold_list = answer['expected_answer']

                # Check if there's a valid expected answer
                has_expected_answer = gold_list and len(gold_list) > 0 and any(g.strip() for g in gold_list)

                # Check if predictions indicate "cannot answer"
                is_cannot_answer_with_subq = is_cannot_answer(prediction_with_subq)
                is_cannot_answer_without_subq = is_cannot_answer(prediction_without_subq)

                em_with_subq = exact_match_score(prediction_with_subq, gold_list)
                f1_with_subq, prec_with_subq, recall_with_subq = f1_score(prediction_with_subq, gold_list)

                em_without_subq = exact_match_score(prediction_without_subq, gold_list)
                f1_without_subq, prec_without_subq, recall_without_subq = f1_score(prediction_without_subq, gold_list)

                # Update "cannot answer" statistics for WITH subquestions
                if is_cannot_answer_with_subq:
                    cannot_answer_stats_with_subq['total_cannot_answer'] += 1
                    if has_expected_answer:
                        cannot_answer_stats_with_subq['cannot_answer_with_gold'] += 1
                    else:
                        cannot_answer_stats_with_subq['cannot_answer_without_gold'] += 1
                else:
                    if em_with_subq or f1_with_subq > 0:
                        cannot_answer_stats_with_subq['answered_correctly'] += 1
                    else:
                        cannot_answer_stats_with_subq['answered_incorrectly'] += 1

                # Update "cannot answer" statistics for WITHOUT subquestions
                if is_cannot_answer_without_subq:
                    cannot_answer_stats_without_subq['total_cannot_answer'] += 1
                    if has_expected_answer:
                        cannot_answer_stats_without_subq['cannot_answer_with_gold'] += 1
                    else:
                        cannot_answer_stats_without_subq['cannot_answer_without_gold'] += 1
                else:
                    if em_without_subq or f1_without_subq > 0:
                        cannot_answer_stats_without_subq['answered_correctly'] += 1
                    else:
                        cannot_answer_stats_without_subq['answered_incorrectly'] += 1

                metrics_with_subq['em'] += float(em_with_subq)
                metrics_with_subq['f1'] += f1_with_subq
                metrics_with_subq['prec'] += prec_with_subq
                metrics_with_subq['recall'] += recall_with_subq

                metrics_without_subq['em'] += float(em_without_subq)
                metrics_without_subq['f1'] += f1_without_subq
                metrics_without_subq['prec'] += prec_without_subq
                metrics_without_subq['recall'] += recall_without_subq
                

                results.append({
                    'id': i + 1,
                    'question': answer['question'],
                    'gold_answers': gold_list,
                    'has_expected_answer': has_expected_answer,
                    'with_subquestions': {
                        'prediction': prediction_with_subq,
                        'is_cannot_answer': is_cannot_answer_with_subq,
                        'exact_match': em_with_subq,
                        'f1_score': f1_with_subq,
                        'precision': prec_with_subq,
                        'recall': recall_with_subq
                    },
                    'without_subquestions': {
                        'prediction': prediction_without_subq,
                        'is_cannot_answer': is_cannot_answer_without_subq,
                        'exact_match': em_without_subq,
                        'f1_score': f1_without_subq,
                        'precision': prec_without_subq,
                        'recall': recall_without_subq
                    }
                })
                
            except Exception as e:
                print(f"An error occurred while processing the {i+1}th answer: {str(e)}")
                print(f"Question answer: {answer}")
                continue
        
        processed_count = len(results)
        if processed_count > 0:
            for metrics in [metrics_with_subq, metrics_without_subq]:
                for k in metrics.keys():
                    metrics[k] = metrics[k] / processed_count
        
        output_data = {
            'total_questions': total_count,
            'processed_questions': processed_count,
            'num_samples_limit': num_samples,
            'metrics_with_subquestions': metrics_with_subq,
            'metrics_without_subquestions': metrics_without_subq,
            'cannot_answer_stats_with_subquestions': cannot_answer_stats_with_subq,
            'cannot_answer_stats_without_subquestions': cannot_answer_stats_without_subq,
            'results': results
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=4)

        # Print evaluation summary
        print("\n===== EVALUATION SUMMARY =====")
        print(f"Total questions: {total_count}")
        print(f"Processed questions: {processed_count}")
        if num_samples:
            print(f"Sample limit: {num_samples}")
        print(f"\nWith Subquestions:")
        print(f"  EM: {metrics_with_subq['em']:.4f}")
        print(f"  F1: {metrics_with_subq['f1']:.4f}")
        print(f"\nWithout Subquestions:")
        print(f"  EM: {metrics_without_subq['em']:.4f}")
        print(f"  F1: {metrics_without_subq['f1']:.4f}")
        print(f"\nResults saved to: {output_file}")
        print("===============================")

    except Exception as e:
        print(f"error in evaluate_answers_subq: {str(e)}")
        import traceback
        traceback.print_exc()

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Evaluate ChainRAG answers")

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input JSONL file with answers"
    )

    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output JSON file with evaluation results"
    )

    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Number of samples to evaluate (default: evaluate all samples)"
    )

    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    evaluate_answers_subq(args.input, args.output, args.num_samples)

