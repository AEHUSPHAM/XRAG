"""
Run Adaptive RAG on MuSiQue dataset and save results.

This script:
1. Loads MuSiQue dataset from musique_train_100.json
2. Runs AdaptiveRAG on each example
3. Saves each sample as it runs in a new timestamped folder
"""

import json
import os
import time
from datetime import datetime
from adaptive_rag import AdaptiveRAG


def load_musique_data(json_path):
    """Load MuSiQue dataset."""
    print(f"Loading dataset from {json_path}...")
    with open(json_path, 'r') as f:
        data = json.load(f)
    print(f"Loaded {len(data)} examples\n")
    return data


def run_adaptive_rag_on_musique(dataset_path, output_folder, num_examples=None):
    """
    Run Adaptive RAG on MuSiQue dataset.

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
    run_folder = os.path.join(output_folder, f"run_{timestamp}")
    os.makedirs(run_folder, exist_ok=True)

    print(f"Results will be saved to: {run_folder}\n")

    # Results storage
    results = {
        'metadata': {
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
        question = example.get('question', '')
        gold_answer = example.get('answer', '')

        print(f"Question: {question}")
        print(f"Gold Answer: {gold_answer}\n")

        # Extract documents for this example
        sample_documents = []
        if 'paragraphs' in example:
            for para in example['paragraphs']:
                doc_id = para.get('title', para.get('idx', f'doc_{len(sample_documents)}'))
                doc_text = para.get('paragraph_text', '')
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

        # Run adaptive RAG (graph-based)
        start_time = time.time()
        try:
            final_answer, graph_structure, final_reasoning, initial_decomposition = rag.answer_question(
                question,
                max_replans=3,
                strategy='dfs'  # Can be 'dfs' or 'bfs'
            )
            elapsed_time = time.time() - start_time
            success = True
            error = None

            # Generate and save visualizations
            vis_folder = os.path.join(run_folder, f"sample_{i+1:03d}_visualizations")
            os.makedirs(vis_folder, exist_ok=True)

            # Text tree visualization
            text_vis = rag.visualize_graph(graph_structure,
                                          output_path=os.path.join(vis_folder, "graph_tree.txt"),
                                          format='text')

            # Mermaid diagram
            mermaid_vis = rag.visualize_graph(graph_structure,
                                             output_path=os.path.join(vis_folder, "graph_mermaid.md"),
                                             format='mermaid')

            # JSON structure
            json_vis = rag.visualize_graph(graph_structure,
                                          output_path=os.path.join(vis_folder, "graph_structure.json"),
                                          format='json')

            print("\n" + text_vis)

        except Exception as e:
            final_answer = ""
            graph_structure = None
            final_reasoning = ""
            initial_decomposition = []
            elapsed_time = time.time() - start_time
            success = False
            error = str(e)
            print(f"⚠ Error processing example {i+1}: {e}\n")

        # Extract leaf nodes from graph for reasoning steps
        leaf_nodes = []
        if graph_structure:
            leaf_nodes = [node for node in graph_structure['nodes'] if node['is_leaf']]

        # Store results
        example_result = {
            'example_id': i + 1,
            'question': question,
            'initial_decomposition': initial_decomposition if success else [],  # First decomposition into sub-queries
            'gold_answer': gold_answer,
            'predicted_answer': final_answer,
            'final_answer_reasoning': final_reasoning if success else "",
            'success': success,
            'error': error,
            'num_documents': len(sample_documents),
            'num_reasoning_steps': len(leaf_nodes),
            'elapsed_time_seconds': elapsed_time,
            'graph_structure': graph_structure if success else None,  # Full graph structure
            'reasoning_steps': [
                {
                    'query': node['query'],  # Resolved query (placeholders replaced)
                    'original_query': node.get('original_query', node['query']),  # Original with placeholders
                    'dependencies': node.get('dependencies', {}),  # {#1: node_id, ...}
                    'depends_on': node.get('depends_on', []),  # [node_ids this depends on]
                    'answer': node['answer'],
                    'reasoning': node.get('reasoning', 'No reasoning provided'),
                    'cited_from': node['cited_from'],
                    'num_retrieved_docs': node.get('num_retrieved_docs', 0),
                    'retrieved_doc_ids': node.get('retrieved_doc_ids', []),  # List of document IDs retrieved
                    'failed': node.get('failed', False),
                    'depth': node.get('depth', 0),
                    'is_leaf': node.get('is_leaf', True)
                }
                for node in leaf_nodes
            ]
        }

        results['examples'].append(example_result)

        # Save individual sample file
        sample_filename = f"sample_{i+1:03d}.json"
        sample_path = os.path.join(run_folder, sample_filename)
        with open(sample_path, 'w') as f:
            json.dump(example_result, f, indent=2)

        print(f"\nPredicted Answer: {final_answer}")
        print(f"Reasoning Steps (Leaf Nodes): {len(leaf_nodes)}")
        if graph_structure:
            print(f"Total Nodes: {graph_structure['metrics']['total_nodes']}")
            print(f"Max Depth: {graph_structure['metrics']['max_depth']}")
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
    print("ADAPTIVE RAG ON MUSIQUE DATASET")
    print("="*80)
    print(f"Dataset: {DATASET_PATH}")
    print(f"Output folder: {OUTPUT_FOLDER}")
    print(f"Examples to process: {'All' if NUM_EXAMPLES is None else NUM_EXAMPLES}")
    print("="*80)

    results = run_adaptive_rag_on_musique(DATASET_PATH, OUTPUT_FOLDER, NUM_EXAMPLES)

    print("\nDone!")
