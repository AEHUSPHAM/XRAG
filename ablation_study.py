"""
Ablation Study: Impact of Removing Supporting Documents

This experiment runs 50 samples where:
1. Baseline: Full RAG pipeline with all documents
2. Ablation: For each supporting document, remove it and re-run pipeline

Results are saved in structured folders with detailed logs.
"""

import json
import os
import numpy as np
from datetime import datetime
from tqdm import tqdm
from simple_rag import SimpleRAG, load_musique_data


def create_results_directory():
    """Create timestamped results directory for this experiment run."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = f"ablation_results_{timestamp}"
    os.makedirs(base_dir, exist_ok=True)
    return base_dir


def run_baseline(rag_system, question, example_id, sample_dir, progress_bar=None):
    """
    Run baseline (full context) experiment.

    Returns:
        Dictionary with full results
    """
    if progress_bar:
        progress_bar.set_description("Baseline")

    print(f"\n{'='*80}")
    print(f"BASELINE RUN: {question[:80]}...")
    print(f"{'='*80}")

    # Run multi-hop QA
    final_answer, hops = rag_system.multi_hop_qa(question, max_hops=3)

    # Calculate metrics
    gct_score, hop_metrics = rag_system.calculate_gct_metrics(hops)

    result = {
        'run_type': 'baseline',
        'example_id': example_id,
        'question': question,
        'final_answer': final_answer,
        'num_hops': len(hops),
        'hops': hops,
        'gct_score': float(gct_score),
        'hop_metrics': hop_metrics
    }

    # Save baseline result
    baseline_file = os.path.join(sample_dir, 'baseline.json')
    with open(baseline_file, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"Baseline GCT Score: {gct_score:.4f}")
    print(f"Saved to: {baseline_file}\n")

    return result


def run_ablation(sample_documents, supporting_doc_id, supporting_doc_title,
                 question, example_id, sample_dir, ablation_idx, progress_bar=None):
    """
    Run ablation experiment with one supporting document removed from the document set.

    Creates a new RAG system with the supporting document excluded before embedding.

    Args:
        sample_documents: List of all documents for this sample
        supporting_doc_id: ID of the supporting document to remove
        supporting_doc_title: Title of the supporting document to remove
        question: The question to answer
        example_id: Sample identifier
        sample_dir: Directory to save results
        ablation_idx: Index of this ablation run
        progress_bar: Optional progress bar to update

    Returns:
        Dictionary with ablation results
    """
    if progress_bar:
        progress_bar.set_description(f"Ablation {ablation_idx}")

    print(f"\n{'-'*80}")
    print(f"ABLATION {ablation_idx}: Removing '{supporting_doc_title}' (ID: {supporting_doc_id})")
    print(f"{'-'*80}")

    # Filter out the supporting document from the document set BEFORE creating RAG
    ablation_documents = [doc for doc in sample_documents if doc['id'] != supporting_doc_id]

    num_docs_removed = len(sample_documents) - len(ablation_documents)
    print(f"Creating RAG with {len(ablation_documents)} documents (removed {num_docs_removed} supporting doc)")

    # Create new RAG instance without the supporting document
    ablation_rag = SimpleRAG(ablation_documents)

    # Run multi-hop QA with the ablated document set
    final_answer, hops = ablation_rag.multi_hop_qa(question, max_hops=3)

    # Calculate metrics
    gct_score, hop_metrics = ablation_rag.calculate_gct_metrics(hops)

    result = {
        'run_type': 'ablation',
        'ablation_index': ablation_idx,
        'example_id': example_id,
        'question': question,
        'removed_document_id': supporting_doc_id,
        'removed_document_title': supporting_doc_title,
        'num_docs_in_ablation': len(ablation_documents),
        'final_answer': final_answer,
        'num_hops': len(hops),
        'hops': hops,
        'gct_score': float(gct_score),
        'hop_metrics': hop_metrics
    }

    # Save ablation result
    ablation_file = os.path.join(sample_dir, f'ablation_{ablation_idx}.json')
    with open(ablation_file, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"Ablation GCT Score: {gct_score:.4f}")
    print(f"Saved to: {ablation_file}\n")

    return result


def run_experiment(data_path='musique/musique_train_5.json', num_samples=50, per_sample_embedding=True):
    """
    Run full ablation study experiment.

    Args:
        data_path: Path to MuSiQue dataset
        num_samples: Number of samples to process (default: 50)
        per_sample_embedding: If True, create separate embeddings for each sample (default: True)
    """
    print("="*80)
    print("ABLATION STUDY: Impact of Removing Supporting Documents")
    print("="*80)

    # Create results directory
    results_dir = create_results_directory()
    print(f"\nResults will be saved to: {results_dir}\n")

    # Load data
    print("Loading MuSiQue dataset...")
    documents, examples = load_musique_data(data_path)
    print(f"Loaded {len(examples)} examples.\n")

    if per_sample_embedding:
        print("Mode: Per-sample embeddings (each sample uses only its own documents)\n")
    else:
        print("Mode: Global embeddings (all samples share same document store)\n")
        # Initialize RAG system with all documents if using global embedding
        print("Initializing RAG system with all documents...")
        rag_global = SimpleRAG(documents)
        print("RAG system ready.\n")

    # Limit to num_samples
    examples_to_process = examples[:num_samples]

    # Overall experiment statistics
    experiment_stats = {
        'num_samples_processed': 0,
        'num_samples_with_supporting_docs': 0,
        'total_ablations': 0,
        'baseline_gct_scores': [],
        'ablation_gct_scores': [],
        'gct_score_drops': []
    }

    # Process each sample with progress bar
    print("\nProcessing samples...")
    with tqdm(total=len(examples_to_process), desc="Overall Progress", unit="sample") as pbar_samples:
        for sample_idx, example in enumerate(examples_to_process, 1):
            print(f"\n\n{'#'*80}")
            print(f"SAMPLE {sample_idx}/{len(examples_to_process)}")
            print(f"{'#'*80}")

            example_id = example.get('id', f'sample_{sample_idx}')
            question = example.get('question', '')
            gold_answer = example.get('answer', '')

            # Create sample subdirectory
            sample_dir = os.path.join(results_dir, f'sample_{sample_idx:03d}')
            os.makedirs(sample_dir, exist_ok=True)

            # Save sample metadata
            metadata = {
                'sample_index': sample_idx,
                'example_id': example_id,
                'question': question,
                'gold_answer': gold_answer,
                'question_decomposition': example.get('question_decomposition', [])
            }

            metadata_file = os.path.join(sample_dir, 'metadata.json')
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)

            print(f"Question: {question}")
            print(f"Gold Answer: {gold_answer}")

            # Extract documents for this specific sample (needed for both modes)
            sample_documents = []
            if 'paragraphs' in example:
                for para in example['paragraphs']:
                    doc_id = para.get('title', para.get('idx', f'doc_{len(sample_documents)}'))
                    doc_text = para.get('paragraph_text', '')
                    if doc_text:
                        sample_documents.append({'id': doc_id, 'text': doc_text})

            if not sample_documents:
                print(f"Warning: No documents found for example {sample_idx}, skipping...")
                pbar_samples.update(1)
                continue

            # Create per-sample RAG instance if needed
            if per_sample_embedding:
                print(f"\nCreating RAG system with {len(sample_documents)} sample-specific documents...")
                rag = SimpleRAG(sample_documents)
            else:
                # Use global RAG system (for baseline only; ablations still need sample_documents)
                rag = rag_global

            # Identify supporting documents
            supporting_docs = []
            for para in example.get('paragraphs', []):
                if para.get('is_supporting', False):
                    supporting_docs.append({
                        'idx': para['idx'],
                        'title': para['title'],
                        'id': para['title']  # Using title as ID to match with retrieved docs
                    })

            print(f"\nFound {len(supporting_docs)} supporting documents:")
            for doc in supporting_docs:
                print(f"  - [{doc['idx']}] {doc['title']}")

            # Create nested progress bar for runs within this sample
            total_runs = 1 + len(supporting_docs)  # 1 baseline + N ablations
            with tqdm(total=total_runs, desc=f"Sample {sample_idx}",
                     leave=False, unit="run", position=1) as pbar_runs:

                # Run baseline
                baseline_result = run_baseline(rag, question, example_id, sample_dir, pbar_runs)
                experiment_stats['baseline_gct_scores'].append(baseline_result['gct_score'])
                pbar_runs.update(1)

                # Run ablations (one per supporting document)
                ablation_results = []
                if supporting_docs:
                    experiment_stats['num_samples_with_supporting_docs'] += 1

                    for ablation_idx, sup_doc in enumerate(supporting_docs, 1):
                        ablation_result = run_ablation(
                            sample_documents, sup_doc['id'], sup_doc['title'],
                            question, example_id, sample_dir, ablation_idx, pbar_runs
                        )
                        ablation_results.append(ablation_result)
                        experiment_stats['ablation_gct_scores'].append(ablation_result['gct_score'])

                        # Calculate GCT score drop
                        gct_drop = baseline_result['gct_score'] - ablation_result['gct_score']
                        experiment_stats['gct_score_drops'].append(gct_drop)
                        experiment_stats['total_ablations'] += 1
                        pbar_runs.update(1)
                else:
                    print("\nNo supporting documents found for this sample. Skipping ablations.")

            # Save sample summary
            sample_summary = {
                'sample_index': sample_idx,
                'example_id': example_id,
                'question': question,
                'gold_answer': gold_answer,
                'num_total_docs': len(sample_documents),
                'num_supporting_docs': len(supporting_docs),
                'baseline_gct_score': baseline_result['gct_score'],
                'baseline_answer': baseline_result['final_answer'],
                'ablations': [
                    {
                        'index': r['ablation_index'],
                        'removed_doc': r['removed_document_title'],
                        'num_docs_in_ablation': r.get('num_docs_in_ablation', len(sample_documents) - 1),
                        'gct_score': r['gct_score'],
                        'gct_drop': baseline_result['gct_score'] - r['gct_score'],
                        'answer': r['final_answer']
                    }
                    for r in ablation_results
                ]
            }

            summary_file = os.path.join(sample_dir, 'summary.json')
            with open(summary_file, 'w') as f:
                json.dump(sample_summary, f, indent=2)

            experiment_stats['num_samples_processed'] += 1

            # Update main progress bar
            pbar_samples.update(1)
            pbar_samples.set_postfix({
                'Baseline GCT': f"{baseline_result['gct_score']:.3f}",
                'Ablations': len(ablation_results)
            })

    # Calculate final statistics
    if experiment_stats['baseline_gct_scores']:
        experiment_stats['avg_baseline_gct'] = float(np.mean(experiment_stats['baseline_gct_scores']))
        experiment_stats['std_baseline_gct'] = float(np.std(experiment_stats['baseline_gct_scores']))

    if experiment_stats['ablation_gct_scores']:
        experiment_stats['avg_ablation_gct'] = float(np.mean(experiment_stats['ablation_gct_scores']))
        experiment_stats['std_ablation_gct'] = float(np.std(experiment_stats['ablation_gct_scores']))

    if experiment_stats['gct_score_drops']:
        experiment_stats['avg_gct_drop'] = float(np.mean(experiment_stats['gct_score_drops']))
        experiment_stats['std_gct_drop'] = float(np.std(experiment_stats['gct_score_drops']))
        experiment_stats['max_gct_drop'] = float(np.max(experiment_stats['gct_score_drops']))
        experiment_stats['min_gct_drop'] = float(np.min(experiment_stats['gct_score_drops']))

    # Save overall experiment statistics
    stats_file = os.path.join(results_dir, 'experiment_statistics.json')
    with open(stats_file, 'w') as f:
        json.dump(experiment_stats, f, indent=2)

    # Print final summary
    print(f"\n\n{'='*80}")
    print("EXPERIMENT COMPLETE")
    print(f"{'='*80}")
    print(f"Samples processed: {experiment_stats['num_samples_processed']}")
    print(f"Samples with supporting docs: {experiment_stats['num_samples_with_supporting_docs']}")
    print(f"Total ablation runs: {experiment_stats['total_ablations']}")
    print(f"\nAverage Baseline GCT Score: {experiment_stats.get('avg_baseline_gct', 0):.4f} "
          f"(±{experiment_stats.get('std_baseline_gct', 0):.4f})")
    print(f"Average Ablation GCT Score: {experiment_stats.get('avg_ablation_gct', 0):.4f} "
          f"(±{experiment_stats.get('std_ablation_gct', 0):.4f})")
    print(f"\nAverage GCT Score Drop: {experiment_stats.get('avg_gct_drop', 0):.4f} "
          f"(±{experiment_stats.get('std_gct_drop', 0):.4f})")
    print(f"Max GCT Score Drop: {experiment_stats.get('max_gct_drop', 0):.4f}")
    print(f"Min GCT Score Drop: {experiment_stats.get('min_gct_drop', 0):.4f}")
    print(f"\nResults saved to: {results_dir}")
    print(f"{'='*80}\n")

    return experiment_stats


if __name__ == "__main__":
    import sys

    # Allow customization via command line
    data_path = sys.argv[1] if len(sys.argv) > 1 else 'musique/musique_train.json'
    num_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    per_sample_embedding = sys.argv[3].lower() != 'false' if len(sys.argv) > 3 else True

    print(f"Configuration:")
    print(f"  Data path: {data_path}")
    print(f"  Number of samples: {num_samples}")
    print(f"  Per-sample embedding: {per_sample_embedding}")
    print()

    # Run experiment
    run_experiment(data_path, num_samples, per_sample_embedding)
