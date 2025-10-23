"""
Calculate Faithfulness Impact metric from RAG results.
Uses counterfactual approach with placebo documents to measure answer dependence on actual context.
"""

import json
import numpy as np
from FlagEmbedding import BGEM3FlagModel
from llm_provider import get_llm_provider
import warnings

warnings.filterwarnings("ignore")

print("Loading models...")

# Embedding model for semantic similarity
embedding_model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)

# LLM for generating placebo answers
# You can switch providers if needed
llm = get_llm_provider(
    provider_type="gemini",
    model_name="gemini-2.5-flash"
)

print("Models loaded.\n")

# Placebo document - generic text with no specific information
PLACEBO_DOC = "This is a generic placeholder document with no specific information about the query. It contains general text that should not provide meaningful answers to specific questions."


def generate_answer_with_llm(query, context_docs, max_tokens=2000, temperature=0.3):
    """
    Generate an answer based on query and documents using LLM.

    Args:
        query: The question to answer
        context_docs: List of document dicts with 'text' key
        max_tokens: Maximum tokens for generation
        temperature: Sampling temperature

    Returns:
        str: Generated answer
    """
    # Combine documents into context
    context = "\n\n".join([f"Document {i+1}: {doc['text']}" for i, doc in enumerate(context_docs)])

    prompt = f"""Answer the question based on the context below. The answer should be a statement that can answer the question with the information from the context.

Context:
{context}

Question: {query}

Answer:"""

    response = llm.generate(prompt, max_tokens=max_tokens, temperature=temperature)

    if not response:
        return "Unable to generate answer"

    # Extract answer
    if "Answer:" in response:
        answer = response.split("Answer:")[-1].strip()
    else:
        answer = response.strip()

    return answer if answer else "Unable to generate answer"


def calculate_faithfulness(query, original_answer):
    """
    Calculate faithfulness impact via counterfactual with placebo document.

    Args:
        query: The question that was answered
        original_answer: The answer generated with actual documents

    Returns:
        dict: Contains faithfulness_impact, similarity, and placebo_answer
    """
    # Generate answer with placebo document
    placebo_answer = generate_answer_with_llm(query, [{'text': PLACEBO_DOC, 'id': 'placebo'}])

    # Encode both answers with BGE-M3 dense embeddings
    embeddings_output = embedding_model.encode(
        [original_answer, placebo_answer],
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False
    )
    embeddings_array = np.array(embeddings_output['dense_vecs'])

    original_vec = embeddings_array[0]
    placebo_vec = embeddings_array[1]

    # Cosine similarity
    similarity = np.dot(original_vec, placebo_vec) / (
        np.linalg.norm(original_vec) * np.linalg.norm(placebo_vec) + 1e-8
    )

    # Faithfulness impact: higher means more different from placebo (more faithful)
    faithfulness_impact = 1 - similarity

    return {
        'faithfulness_impact': float(faithfulness_impact),
        'similarity_to_placebo': float(similarity),
        'placebo_answer': placebo_answer
    }


def calculate_faithfulness_from_results(results_path, output_path=None):
    """
    Calculate faithfulness metrics from saved RAG results.

    Args:
        results_path: Path to rag_results.json
        output_path: Optional path to save results (default: faithfulness_results.json)
    """
    # Load RAG results
    print(f"Loading results from {results_path}...")
    with open(results_path, 'r') as f:
        results = json.load(f)

    print(f"Loaded {len(results)} examples.\n")

    # Calculate faithfulness for each hop in each example
    for i, example in enumerate(results):
        print(f"Processing example {i+1}/{len(results)}: {example['question'][:80]}...")

        hops = example.get('hops', [])
        faithfulness_scores = []

        for hop in hops:
            hop_num = hop['hop']
            query = hop.get('query_for_relevance', hop['subquestion'])
            answer = hop['answer']

            faith_metrics = calculate_faithfulness(query, answer)
            faithfulness_impact = faith_metrics['faithfulness_impact']
            faithfulness_scores.append(faithfulness_impact)

            print(f"  Hop {hop_num} - Faithfulness: {faithfulness_impact:.4f} "
                  f"(similarity to placebo: {faith_metrics['similarity_to_placebo']:.4f})")

            # Add to hop_metrics if it exists, otherwise create it
            if 'hop_metrics' not in example:
                example['hop_metrics'] = []

            # Update or create hop metric entry
            if len(example['hop_metrics']) >= hop_num:
                example['hop_metrics'][hop_num - 1].update({
                    'faithfulness_impact': faithfulness_impact,
                    'similarity_to_placebo': faith_metrics['similarity_to_placebo'],
                    'placebo_answer': faith_metrics['placebo_answer']
                })
            else:
                # Pad if needed
                while len(example['hop_metrics']) < hop_num - 1:
                    example['hop_metrics'].append({'hop': len(example['hop_metrics']) + 1})

                example['hop_metrics'].append({
                    'hop': hop_num,
                    'faithfulness_impact': faithfulness_impact,
                    'similarity_to_placebo': faith_metrics['similarity_to_placebo'],
                    'placebo_answer': faith_metrics['placebo_answer']
                })

        # Store average faithfulness for the example
        example['avg_faithfulness'] = float(np.mean(faithfulness_scores)) if faithfulness_scores else 0.0
        print(f"  Average faithfulness: {example['avg_faithfulness']:.4f}\n")

    # Calculate overall statistics
    avg_faithfulness = np.mean([r['avg_faithfulness'] for r in results])
    print(f"\n{'='*60}")
    print(f"Overall Average Faithfulness: {avg_faithfulness:.4f}")
    print(f"{'='*60}\n")

    # Save updated results
    if output_path is None:
        output_path = 'faithfulness_results.json'

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {output_path}")

    return results


if __name__ == "__main__":
    import sys

    # Default to rag_results.json if no argument provided
    results_path = sys.argv[1] if len(sys.argv) > 1 else 'rag_results.json'
    output_path = sys.argv[2] if len(sys.argv) > 2 else 'faithfulness_results.json'

    calculate_faithfulness_from_results(results_path, output_path)
