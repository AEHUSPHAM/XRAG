"""
Calculate P_entail (Entailment) metric from RAG results.
Uses NLI model to determine if retrieved documents entail the generated answer.
"""

import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import warnings

warnings.filterwarnings("ignore")

print("Loading NLI model...")
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

nli_model_name = 'MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli'
nli_tokenizer = AutoTokenizer.from_pretrained(nli_model_name)
nli_model = AutoModelForSequenceClassification.from_pretrained(nli_model_name).to(device)

print(f"Model loaded on {device}.\n")


def calculate_entailment(premise_docs, hypothesis_answer):
    """
    Calculate entailment score using NLI model.

    Args:
        premise_docs: List of document dicts with 'text' key (or single combined string)
        hypothesis_answer: The generated answer to check entailment for

    Returns:
        dict: Contains entailment score and full prediction breakdown
    """
    # Combine documents into single premise
    if isinstance(premise_docs, list):
        combined_doc = "\n".join([doc['text'] for doc in premise_docs])
    else:
        combined_doc = premise_docs

    # Tokenize and run through NLI model
    nli_input = nli_tokenizer(combined_doc, hypothesis_answer, truncation=True, return_tensors="pt")
    nli_input = {k: v.to(device) for k, v in nli_input.items()}

    with torch.no_grad():
        nli_output = nli_model(**nli_input)
        prediction = torch.softmax(nli_output.logits[0], -1).tolist()

    # prediction is [entailment, neutral, contradiction]
    return {
        'entailment': prediction[0],
        'neutral': prediction[1],
        'contradiction': prediction[2]
    }


def calculate_entailment_from_results(results_path, output_path=None):
    """
    Calculate entailment metrics from saved RAG results.

    Args:
        results_path: Path to rag_results.json
        output_path: Optional path to save results (default: entailment_results.json)
    """
    # Load RAG results
    print(f"Loading results from {results_path}...")
    with open(results_path, 'r') as f:
        results = json.load(f)

    print(f"Loaded {len(results)} examples.\n")

    # Calculate entailment for each hop in each example
    for i, example in enumerate(results):
        print(f"Processing example {i+1}/{len(results)}: {example['question'][:80]}...")

        hops = example.get('hops', [])
        entailment_scores = []

        for hop in hops:
            hop_num = hop['hop']
            retrieved_docs = hop['retrieved_docs']
            answer = hop['answer']

            nli_scores = calculate_entailment(retrieved_docs, answer)
            p_entail = nli_scores['entailment']
            entailment_scores.append(float(p_entail))

            print(f"  Hop {hop_num} - P_entail: {p_entail:.4f} "
                  f"(neutral: {nli_scores['neutral']:.4f}, "
                  f"contradiction: {nli_scores['contradiction']:.4f})")

            # Add to hop_metrics if it exists, otherwise create it
            if 'hop_metrics' not in example:
                example['hop_metrics'] = []

            # Update or create hop metric entry
            if len(example['hop_metrics']) >= hop_num:
                example['hop_metrics'][hop_num - 1].update({
                    'p_entail': float(p_entail),
                    'nli_neutral': float(nli_scores['neutral']),
                    'nli_contradiction': float(nli_scores['contradiction'])
                })
            else:
                # Pad if needed
                while len(example['hop_metrics']) < hop_num - 1:
                    example['hop_metrics'].append({'hop': len(example['hop_metrics']) + 1})

                example['hop_metrics'].append({
                    'hop': hop_num,
                    'p_entail': float(p_entail),
                    'nli_neutral': float(nli_scores['neutral']),
                    'nli_contradiction': float(nli_scores['contradiction'])
                })

        # Store average entailment for the example
        example['avg_entailment'] = float(np.mean(entailment_scores)) if entailment_scores else 0.0
        print(f"  Average entailment: {example['avg_entailment']:.4f}\n")

    # Calculate overall statistics
    avg_entailment = np.mean([r['avg_entailment'] for r in results])
    print(f"\n{'='*60}")
    print(f"Overall Average Entailment: {avg_entailment:.4f}")
    print(f"{'='*60}\n")

    # Save updated results
    if output_path is None:
        output_path = 'entailment_results.json'

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {output_path}")

    return results


if __name__ == "__main__":
    import sys

    # Default to rag_results.json if no argument provided
    results_path = sys.argv[1] if len(sys.argv) > 1 else 'rag_results.json'
    output_path = sys.argv[2] if len(sys.argv) > 2 else 'entailment_results.json'

    calculate_entailment_from_results(results_path, output_path)
