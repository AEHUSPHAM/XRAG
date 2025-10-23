"""
Ablation Study Results Analyzer

This script analyzes the results from ablation study experiments and generates:
1. Overall statistics and visualizations
2. Per-sample analysis showing impact of removing supporting documents
3. GCT metric breakdowns (P_rel, P_entail, Faithfulness)
4. Document importance rankings
5. Error analysis and failure cases
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
import pandas as pd

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def load_ablation_results(results_dir):
    """
    Load all ablation study results from a directory.

    Returns:
        samples: List of dicts containing baseline and ablation results for each sample
    """
    results_dir = Path(results_dir)
    samples = []

    # Get all sample directories
    sample_dirs = sorted([d for d in results_dir.iterdir() if d.is_dir() and d.name.startswith('sample_')])

    for sample_dir in sample_dirs:
        sample_data = {
            'sample_dir': sample_dir.name,
            'baseline': None,
            'ablations': [],
            'summary': None
        }

        # Load baseline
        baseline_file = sample_dir / 'baseline.json'
        if baseline_file.exists():
            with open(baseline_file, 'r') as f:
                sample_data['baseline'] = json.load(f)

        # Load summary if exists
        summary_file = sample_dir / 'summary.json'
        if summary_file.exists():
            with open(summary_file, 'r') as f:
                sample_data['summary'] = json.load(f)

        # Load all ablation files
        ablation_files = sorted(sample_dir.glob('ablation_*.json'))
        for ablation_file in ablation_files:
            with open(ablation_file, 'r') as f:
                sample_data['ablations'].append(json.load(f))

        if sample_data['baseline'] or sample_data['ablations']:
            samples.append(sample_data)

    print(f"Loaded {len(samples)} samples from {results_dir}")
    return samples


def calculate_overall_statistics(samples):
    """Calculate overall statistics across all samples."""
    stats = {
        'num_samples': len(samples),
        'baseline_gct_scores': [],
        'ablation_gct_scores': [],
        'gct_drops': [],
        'baseline_hop_counts': [],
        'ablation_hop_counts': [],
        'num_supporting_docs_per_sample': [],
        'p_rel_scores': {'baseline': [], 'ablation': []},
        'p_entail_scores': {'baseline': [], 'ablation': []},
        'faithfulness_scores': {'baseline': [], 'ablation': []},
    }

    for sample in samples:
        if sample['baseline']:
            stats['baseline_gct_scores'].append(sample['baseline']['gct_score'])
            stats['baseline_hop_counts'].append(sample['baseline']['num_hops'])

            # Collect baseline metrics
            for hop_metric in sample['baseline'].get('hop_metrics', []):
                stats['p_rel_scores']['baseline'].append(hop_metric['p_rel'])
                stats['p_entail_scores']['baseline'].append(hop_metric['p_entail'])
                stats['faithfulness_scores']['baseline'].append(hop_metric['faithfulness_impact'])

        num_ablations = len(sample['ablations'])
        stats['num_supporting_docs_per_sample'].append(num_ablations)

        for ablation in sample['ablations']:
            stats['ablation_gct_scores'].append(ablation['gct_score'])
            stats['ablation_hop_counts'].append(ablation['num_hops'])

            # Collect ablation metrics
            for hop_metric in ablation.get('hop_metrics', []):
                stats['p_rel_scores']['ablation'].append(hop_metric['p_rel'])
                stats['p_entail_scores']['ablation'].append(hop_metric['p_entail'])
                stats['faithfulness_scores']['ablation'].append(hop_metric['faithfulness_impact'])

            # Calculate GCT drop
            if sample['baseline']:
                gct_drop = sample['baseline']['gct_score'] - ablation['gct_score']
                stats['gct_drops'].append({
                    'drop': gct_drop,
                    'removed_doc': ablation.get('removed_document_title', 'Unknown'),
                    'sample': sample['sample_dir'],
                    'baseline_gct': sample['baseline']['gct_score'],
                    'ablation_gct': ablation['gct_score']
                })

    return stats


def analyze_document_importance(samples):
    """Analyze which documents have the highest impact when removed."""
    doc_impacts = []

    for sample in samples:
        if not sample['baseline']:
            continue

        baseline_gct = sample['baseline']['gct_score']
        baseline_answer = sample['baseline'].get('final_answer', '').strip().lower()

        for ablation in sample['ablations']:
            doc_title = ablation.get('removed_document_title', 'Unknown')
            ablation_gct = ablation['gct_score']
            ablation_answer = ablation.get('final_answer', '').strip().lower()
            gct_drop = baseline_gct - ablation_gct

            # Check if answers match
            answer_matches = (baseline_answer == ablation_answer)

            doc_impacts.append({
                'document': doc_title,
                'sample': sample['sample_dir'],
                'question': ablation.get('question', ''),
                'gct_drop': gct_drop,
                'baseline_gct': baseline_gct,
                'ablation_gct': ablation_gct,
                'impact_percentage': (gct_drop / baseline_gct * 100) if baseline_gct > 0 else 0,
                'baseline_answer': sample['baseline'].get('final_answer', ''),
                'ablation_answer': ablation.get('final_answer', ''),
                'answer_matches': answer_matches
            })

    return doc_impacts


def analyze_hop_performance(samples):
    """Analyze performance at each hop level."""
    hop_analysis = defaultdict(lambda: {
        'baseline': {'p_rel': [], 'p_entail': [], 'faithfulness': [], 'link_score': []},
        'ablation': {'p_rel': [], 'p_entail': [], 'faithfulness': [], 'link_score': []}
    })

    for sample in samples:
        if sample['baseline']:
            for hop_metric in sample['baseline'].get('hop_metrics', []):
                hop_num = hop_metric['hop']
                hop_analysis[hop_num]['baseline']['p_rel'].append(hop_metric['p_rel'])
                hop_analysis[hop_num]['baseline']['p_entail'].append(hop_metric['p_entail'])
                hop_analysis[hop_num]['baseline']['faithfulness'].append(hop_metric['faithfulness_impact'])
                hop_analysis[hop_num]['baseline']['link_score'].append(hop_metric['link_score'])

        for ablation in sample['ablations']:
            for hop_metric in ablation.get('hop_metrics', []):
                hop_num = hop_metric['hop']
                hop_analysis[hop_num]['ablation']['p_rel'].append(hop_metric['p_rel'])
                hop_analysis[hop_num]['ablation']['p_entail'].append(hop_metric['p_entail'])
                hop_analysis[hop_num]['ablation']['faithfulness'].append(hop_metric['faithfulness_impact'])
                hop_analysis[hop_num]['ablation']['link_score'].append(hop_metric['link_score'])

    return hop_analysis


def analyze_answer_consistency(samples):
    """
    Analyze how often ablation runs produce the same answer as baseline.
    Also compares answers with gold/expected answer.

    Returns:
        answer_stats: Dictionary with consistency statistics
    """
    answer_stats = {
        'total_ablations': 0,
        'same_as_baseline': 0,
        'different_from_baseline': 0,
        'same_as_baseline_percentage': 0,
        'baseline_correct': 0,
        'baseline_incorrect': 0,
        'baseline_accuracy': 0,
        'ablation_correct': 0,
        'ablation_incorrect': 0,
        'ablation_accuracy': 0,
        # New: Correctness comparison
        'both_correct': 0,  # Both baseline and ablation correct
        'both_incorrect': 0,  # Both baseline and ablation incorrect
        'baseline_correct_ablation_wrong': 0,  # Baseline correct, ablation wrong (degradation)
        'baseline_wrong_ablation_correct': 0,  # Baseline wrong, ablation correct (improvement)
        'per_sample': []
    }

    total_samples_with_gold = 0

    for sample in samples:
        if not sample['baseline']:
            continue

        baseline_answer = sample['baseline'].get('final_answer', '').strip().lower()
        gold_answer = sample['summary'].get('gold_answer', '').strip().lower() if sample['summary'] else ''

        sample_stats = {
            'sample': sample['sample_dir'],
            'question': sample['baseline'].get('question', ''),
            'baseline_answer': sample['baseline'].get('final_answer', ''),
            'gold_answer': sample['summary'].get('gold_answer', '') if sample['summary'] else '',
            'total_ablations': len(sample['ablations']),
            'same_as_baseline_count': 0,
            'baseline_correct': False,
            'ablations': []
        }

        # Check if baseline is correct
        if gold_answer:
            total_samples_with_gold += 1
            baseline_correct = gold_answer in baseline_answer
            sample_stats['baseline_correct'] = baseline_correct
            if baseline_correct:
                answer_stats['baseline_correct'] += 1
            else:
                answer_stats['baseline_incorrect'] += 1

        for ablation in sample['ablations']:
            ablation_answer = ablation.get('final_answer', '').strip().lower()
            matches_baseline = (baseline_answer == ablation_answer)

            # Check if ablation answer is correct
            ablation_correct = False
            if gold_answer:
                ablation_correct = gold_answer in ablation_answer
                if ablation_correct:
                    answer_stats['ablation_correct'] += 1
                else:
                    answer_stats['ablation_incorrect'] += 1

                # Categorize correctness comparison
                if baseline_correct and ablation_correct:
                    answer_stats['both_correct'] += 1
                elif not baseline_correct and not ablation_correct:
                    answer_stats['both_incorrect'] += 1
                elif baseline_correct and not ablation_correct:
                    answer_stats['baseline_correct_ablation_wrong'] += 1
                elif not baseline_correct and ablation_correct:
                    answer_stats['baseline_wrong_ablation_correct'] += 1

            answer_stats['total_ablations'] += 1
            if matches_baseline:
                answer_stats['same_as_baseline'] += 1
                sample_stats['same_as_baseline_count'] += 1
            else:
                answer_stats['different_from_baseline'] += 1

            sample_stats['ablations'].append({
                'removed_doc': ablation.get('removed_document_title', 'Unknown'),
                'ablation_answer': ablation.get('final_answer', ''),
                'matches_baseline': matches_baseline,
                'correct': ablation_correct
            })

        sample_stats['same_as_baseline_percentage'] = (
            sample_stats['same_as_baseline_count'] / sample_stats['total_ablations'] * 100
            if sample_stats['total_ablations'] > 0 else 0
        )
        answer_stats['per_sample'].append(sample_stats)

    if answer_stats['total_ablations'] > 0:
        answer_stats['same_as_baseline_percentage'] = (
            answer_stats['same_as_baseline'] / answer_stats['total_ablations'] * 100
        )

    if total_samples_with_gold > 0:
        answer_stats['baseline_accuracy'] = (
            answer_stats['baseline_correct'] / total_samples_with_gold * 100
        )

    if answer_stats['total_ablations'] > 0:
        answer_stats['ablation_accuracy'] = (
            answer_stats['ablation_correct'] / answer_stats['total_ablations'] * 100
        )

    return answer_stats


def plot_gct_comparison(stats, output_dir):
    """Plot baseline vs ablation GCT scores."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. Distribution comparison
    ax = axes[0, 0]
    ax.hist(stats['baseline_gct_scores'], bins=20, alpha=0.6, label='Baseline', color='blue')
    ax.hist(stats['ablation_gct_scores'], bins=20, alpha=0.6, label='Ablation', color='red')
    ax.set_xlabel('GCT Score')
    ax.set_ylabel('Frequency')
    ax.set_title('GCT Score Distribution: Baseline vs Ablation')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Box plot comparison
    ax = axes[0, 1]
    data_to_plot = [stats['baseline_gct_scores'], stats['ablation_gct_scores']]
    ax.boxplot(data_to_plot, labels=['Baseline', 'Ablation'])
    ax.set_ylabel('GCT Score')
    ax.set_title('GCT Score Distribution')
    ax.grid(True, alpha=0.3)

    # 3. GCT Drop distribution
    ax = axes[1, 0]
    drops = [d['drop'] for d in stats['gct_drops']]
    ax.hist(drops, bins=20, color='orange', alpha=0.7)
    ax.set_xlabel('GCT Score Drop')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of GCT Score Drops\n(Baseline - Ablation)')
    ax.axvline(np.mean(drops), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(drops):.4f}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Scatter: Baseline vs Ablation
    ax = axes[1, 1]
    baseline_scores = [d['baseline_gct'] for d in stats['gct_drops']]
    ablation_scores = [d['ablation_gct'] for d in stats['gct_drops']]
    ax.scatter(baseline_scores, ablation_scores, alpha=0.5)

    # Add diagonal line (y=x)
    max_val = max(max(baseline_scores), max(ablation_scores))
    ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='y=x (no change)')

    ax.set_xlabel('Baseline GCT Score')
    ax.set_ylabel('Ablation GCT Score')
    ax.set_title('Baseline vs Ablation GCT Scores')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_file = output_dir / 'gct_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved GCT comparison plot to {output_file}")
    plt.close()


def plot_metric_breakdown(stats, output_dir):
    """Plot breakdown of GCT components (P_rel, P_entail, Faithfulness)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    metrics = [
        ('p_rel_scores', 'Retrieval Relevance (P_rel)'),
        ('p_entail_scores', 'Grounded Entailment (P_entail)'),
        ('faithfulness_scores', 'Faithfulness Impact')
    ]

    for idx, (metric_key, title) in enumerate(metrics):
        ax = axes[idx]
        baseline_data = stats[metric_key]['baseline']
        ablation_data = stats[metric_key]['ablation']

        data_to_plot = [baseline_data, ablation_data]
        bp = ax.boxplot(data_to_plot, labels=['Baseline', 'Ablation'], patch_artist=True)

        # Color the boxes
        bp['boxes'][0].set_facecolor('lightblue')
        bp['boxes'][1].set_facecolor('lightcoral')

        ax.set_ylabel('Score')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        # Add mean values as text
        baseline_mean = np.mean(baseline_data)
        ablation_mean = np.mean(ablation_data)
        ax.text(1, ax.get_ylim()[1]*0.95, f'μ={baseline_mean:.3f}', ha='center', fontsize=9)
        ax.text(2, ax.get_ylim()[1]*0.95, f'μ={ablation_mean:.3f}', ha='center', fontsize=9)

    plt.tight_layout()
    output_file = output_dir / 'metric_breakdown.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved metric breakdown plot to {output_file}")
    plt.close()


def plot_hop_analysis(hop_analysis, output_dir):
    """Plot performance metrics by hop number."""
    hop_nums = sorted(hop_analysis.keys())

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    metrics = ['p_rel', 'p_entail', 'faithfulness', 'link_score']
    titles = ['Retrieval Relevance (P_rel)', 'Grounded Entailment (P_entail)',
              'Faithfulness Impact', 'Link Score']

    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx // 2, idx % 2]

        baseline_means = [np.mean(hop_analysis[h]['baseline'][metric]) for h in hop_nums]
        baseline_stds = [np.std(hop_analysis[h]['baseline'][metric]) for h in hop_nums]
        ablation_means = [np.mean(hop_analysis[h]['ablation'][metric]) for h in hop_nums]
        ablation_stds = [np.std(hop_analysis[h]['ablation'][metric]) for h in hop_nums]

        x = np.array(hop_nums)
        width = 0.35

        ax.bar(x - width/2, baseline_means, width, yerr=baseline_stds,
               label='Baseline', alpha=0.7, capsize=5)
        ax.bar(x + width/2, ablation_means, width, yerr=ablation_stds,
               label='Ablation', alpha=0.7, capsize=5)

        ax.set_xlabel('Hop Number')
        ax.set_ylabel('Score')
        ax.set_title(title)
        ax.set_xticks(hop_nums)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    output_file = output_dir / 'hop_analysis.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved hop analysis plot to {output_file}")
    plt.close()


def plot_answer_consistency(answer_stats, output_dir):
    """Plot answer consistency analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Consistency with baseline (pie chart)
    ax = axes[0, 0]
    sizes = [answer_stats['same_as_baseline'], answer_stats['different_from_baseline']]
    labels = [f"Same as Baseline\n({answer_stats['same_as_baseline']})",
              f"Different from Baseline\n({answer_stats['different_from_baseline']})"]
    colors = ['#90EE90', '#FFB6C6']  # Light green and light red
    explode = (0.05, 0.05)

    ax.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
           shadow=True, startangle=90, textprops={'fontsize': 10, 'weight': 'bold'})
    ax.set_title(f'Answer Consistency with Baseline\n'
                 f'Total Ablations: {answer_stats["total_ablations"]}',
                 fontsize=12, weight='bold')

    # 2. Accuracy comparison (bar chart)
    ax = axes[0, 1]
    categories = ['Baseline', 'Ablations']
    accuracies = [answer_stats['baseline_accuracy'], answer_stats['ablation_accuracy']]
    colors_bar = ['#4CAF50', '#FF9800']

    bars = ax.bar(categories, accuracies, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax.set_ylabel('Accuracy (%)', fontsize=11, weight='bold')
    ax.set_title('Answer Accuracy vs Gold Answer', fontsize=12, weight='bold')
    ax.set_ylim(0, 110)
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{height:.1f}%',
                ha='center', va='bottom', fontsize=10, weight='bold')

    # Add counts below bars
    ax.text(0, -8, f'Correct: {answer_stats["baseline_correct"]}\n'
                   f'Incorrect: {answer_stats["baseline_incorrect"]}',
            ha='center', fontsize=8)
    ax.text(1, -8, f'Correct: {answer_stats["ablation_correct"]}\n'
                   f'Incorrect: {answer_stats["ablation_incorrect"]}',
            ha='center', fontsize=8)

    # 3. Correctness breakdown (stacked bar chart)
    ax = axes[1, 0]
    categories_breakdown = ['Both\nCorrect', 'Both\nIncorrect', 'Baseline OK\nAblation Wrong', 'Baseline Wrong\nAblation OK']
    counts = [
        answer_stats['both_correct'],
        answer_stats['both_incorrect'],
        answer_stats['baseline_correct_ablation_wrong'],
        answer_stats['baseline_wrong_ablation_correct']
    ]
    colors_breakdown = ['#4CAF50', '#F44336', '#FF9800', '#2196F3']

    bars = ax.bar(range(len(categories_breakdown)), counts, color=colors_breakdown, alpha=0.7, edgecolor='black')
    ax.set_xticks(range(len(categories_breakdown)))
    ax.set_xticklabels(categories_breakdown, fontsize=9)
    ax.set_ylabel('Count', fontsize=11, weight='bold')
    ax.set_title('Correctness Comparison:\nBaseline vs Ablation', fontsize=12, weight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        percentage = (counts[i] / answer_stats['total_ablations'] * 100) if answer_stats['total_ablations'] > 0 else 0
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{int(height)}\n({percentage:.1f}%)',
                ha='center', va='bottom', fontsize=8)

    # 4. Per-sample consistency
    ax = axes[1, 1]
    sample_percentages = [s['same_as_baseline_percentage'] for s in answer_stats['per_sample']]

    ax.hist(sample_percentages, bins=10, color='skyblue', edgecolor='black', alpha=0.7)
    ax.set_xlabel('% of Ablations with Same Answer as Baseline', fontsize=10)
    ax.set_ylabel('Number of Samples', fontsize=10)
    ax.set_title('Distribution of Answer Consistency\nper Sample', fontsize=11, weight='bold')
    ax.axvline(np.mean(sample_percentages), color='red', linestyle='--',
               linewidth=2, label=f'Mean: {np.mean(sample_percentages):.1f}%')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_file = output_dir / 'answer_consistency.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved answer consistency plot to {output_file}")
    plt.close()


def plot_top_impactful_docs(doc_impacts, output_dir, top_n=15):
    """Plot documents with highest impact when removed."""
    # Sort by GCT drop
    sorted_impacts = sorted(doc_impacts, key=lambda x: x['gct_drop'], reverse=True)
    top_impacts = sorted_impacts[:top_n]

    fig, ax = plt.subplots(figsize=(12, 8))

    doc_labels = [f"{d['document'][:40]}..." if len(d['document']) > 40 else d['document']
                  for d in top_impacts]
    gct_drops = [d['gct_drop'] for d in top_impacts]

    colors = ['red' if drop > 0 else 'green' for drop in gct_drops]

    y_pos = np.arange(len(doc_labels))
    ax.barh(y_pos, gct_drops, color=colors, alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(doc_labels, fontsize=9)
    ax.set_xlabel('GCT Score Drop (Baseline - Ablation)')
    ax.set_title(f'Top {top_n} Most Impactful Documents When Removed\n(Positive = Performance Decrease)')
    ax.axvline(0, color='black', linewidth=0.8)
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    output_file = output_dir / 'top_impactful_documents.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved top impactful documents plot to {output_file}")
    plt.close()


def generate_summary_report(stats, doc_impacts, hop_analysis, answer_stats, output_dir):
    """Generate a text summary report."""
    report = []
    report.append("=" * 80)
    report.append("ABLATION STUDY ANALYSIS REPORT")
    report.append("=" * 80)
    report.append("")

    # Overall statistics
    report.append("OVERALL STATISTICS")
    report.append("-" * 80)
    report.append(f"Total samples analyzed: {stats['num_samples']}")
    report.append(f"Total ablation runs: {len(stats['gct_drops'])}")
    report.append(f"Average supporting docs per sample: {np.mean(stats['num_supporting_docs_per_sample']):.2f}")
    report.append("")

    # Answer Consistency Analysis
    report.append("ANSWER CONSISTENCY ANALYSIS")
    report.append("-" * 80)
    report.append(f"Total ablations analyzed: {answer_stats['total_ablations']}")
    report.append("")

    report.append("Consistency with Baseline:")
    report.append(f"  Same answer as baseline: {answer_stats['same_as_baseline']} "
                 f"({answer_stats['same_as_baseline_percentage']:.1f}%)")
    report.append(f"  Different from baseline: {answer_stats['different_from_baseline']} "
                 f"({100 - answer_stats['same_as_baseline_percentage']:.1f}%)")
    report.append("")

    report.append("Accuracy vs Gold Answer:")
    report.append(f"  Baseline Accuracy:  {answer_stats['baseline_accuracy']:.1f}% "
                 f"({answer_stats['baseline_correct']} correct, {answer_stats['baseline_incorrect']} incorrect)")
    report.append(f"  Ablation Accuracy:  {answer_stats['ablation_accuracy']:.1f}% "
                 f"({answer_stats['ablation_correct']} correct, {answer_stats['ablation_incorrect']} incorrect)")
    report.append(f"  Accuracy Drop:      {answer_stats['baseline_accuracy'] - answer_stats['ablation_accuracy']:.1f}%")
    report.append("")

    report.append("Correctness Breakdown (Baseline vs Ablation):")
    report.append(f"  Both Correct:                 {answer_stats['both_correct']} "
                 f"({answer_stats['both_correct'] / answer_stats['total_ablations'] * 100:.1f}%)")
    report.append(f"  Both Incorrect:               {answer_stats['both_incorrect']} "
                 f"({answer_stats['both_incorrect'] / answer_stats['total_ablations'] * 100:.1f}%)")
    report.append(f"  Baseline Correct, Ablation Wrong (Degradation):  {answer_stats['baseline_correct_ablation_wrong']} "
                 f"({answer_stats['baseline_correct_ablation_wrong'] / answer_stats['total_ablations'] * 100:.1f}%)")
    report.append(f"  Baseline Wrong, Ablation Correct (Improvement):  {answer_stats['baseline_wrong_ablation_correct']} "
                 f"({answer_stats['baseline_wrong_ablation_correct'] / answer_stats['total_ablations'] * 100:.1f}%)")
    report.append("")

    report.append("Interpretation:")
    report.append(f"  - {answer_stats['same_as_baseline_percentage']:.1f}% of ablations maintained the same answer")
    report.append(f"    as baseline despite removing a supporting document")
    report.append(f"  - Removing supporting documents decreased accuracy by "
                 f"{answer_stats['baseline_accuracy'] - answer_stats['ablation_accuracy']:.1f}%,")
    report.append(f"    showing their importance for correct answers")
    report.append("")

    # Show some examples of answer changes
    report.append("EXAMPLES OF ANSWER CHANGES (first 5):")
    report.append("-" * 80)
    change_count = 0
    for sample_stat in answer_stats['per_sample']:
        for ablation in sample_stat['ablations']:
            if not ablation['matches_baseline'] and change_count < 5:
                report.append(f"Sample: {sample_stat['sample']}")
                report.append(f"Question: {sample_stat['question'][:70]}...")
                report.append(f"Removed: {ablation['removed_doc'][:50]}")
                report.append(f"  Baseline:  {sample_stat['baseline_answer'][:80]}")
                report.append(f"  Ablation:  {ablation['ablation_answer'][:80]}")
                report.append("")
                change_count += 1
                if change_count >= 5:
                    break
        if change_count >= 5:
            break
    report.append("")

    # GCT Score Analysis
    report.append("GCT SCORE ANALYSIS")
    report.append("-" * 80)
    baseline_mean = np.mean(stats['baseline_gct_scores'])
    baseline_std = np.std(stats['baseline_gct_scores'])
    ablation_mean = np.mean(stats['ablation_gct_scores'])
    ablation_std = np.std(stats['ablation_gct_scores'])

    report.append(f"Baseline GCT Score:  {baseline_mean:.4f} ± {baseline_std:.4f}")
    report.append(f"Ablation GCT Score:  {ablation_mean:.4f} ± {ablation_std:.4f}")
    report.append(f"Average GCT Drop:    {baseline_mean - ablation_mean:.4f}")
    report.append("")

    drops = [d['drop'] for d in stats['gct_drops']]
    report.append(f"GCT Drop Statistics:")
    report.append(f"  Mean:    {np.mean(drops):.4f}")
    report.append(f"  Median:  {np.median(drops):.4f}")
    report.append(f"  Std Dev: {np.std(drops):.4f}")
    report.append(f"  Min:     {np.min(drops):.4f}")
    report.append(f"  Max:     {np.max(drops):.4f}")
    report.append("")

    # Metric Component Analysis
    report.append("METRIC COMPONENT ANALYSIS")
    report.append("-" * 80)

    for metric_name, display_name in [
        ('p_rel_scores', 'Retrieval Relevance (P_rel)'),
        ('p_entail_scores', 'Grounded Entailment (P_entail)'),
        ('faithfulness_scores', 'Faithfulness Impact')
    ]:
        baseline_vals = stats[metric_name]['baseline']
        ablation_vals = stats[metric_name]['ablation']
        report.append(f"{display_name}:")
        report.append(f"  Baseline: {np.mean(baseline_vals):.4f} ± {np.std(baseline_vals):.4f}")
        report.append(f"  Ablation: {np.mean(ablation_vals):.4f} ± {np.std(ablation_vals):.4f}")
        report.append(f"  Δ Change: {np.mean(ablation_vals) - np.mean(baseline_vals):.4f}")
        report.append("")

    # Top impactful documents
    report.append("TOP 10 MOST IMPACTFUL DOCUMENTS (Highest GCT Drop)")
    report.append("-" * 80)
    sorted_impacts = sorted(doc_impacts, key=lambda x: x['gct_drop'], reverse=True)
    for i, impact in enumerate(sorted_impacts[:10], 1):
        report.append(f"{i:2d}. {impact['document'][:60]}")
        report.append(f"    GCT Drop: {impact['gct_drop']:.4f} ({impact['impact_percentage']:.1f}%)")
        report.append(f"    Sample: {impact['sample']}")
        report.append("")

    # Bottom impactful documents (or improvements)
    report.append("TOP 10 LEAST IMPACTFUL DOCUMENTS (Lowest GCT Drop)")
    report.append("-" * 80)
    for i, impact in enumerate(sorted_impacts[-10:][::-1], 1):
        report.append(f"{i:2d}. {impact['document'][:60]}")
        report.append(f"    GCT Drop: {impact['gct_drop']:.4f} ({impact['impact_percentage']:.1f}%)")
        report.append(f"    Sample: {impact['sample']}")
        report.append("")

    # Hop-level analysis
    report.append("HOP-LEVEL PERFORMANCE")
    report.append("-" * 80)
    for hop_num in sorted(hop_analysis.keys()):
        report.append(f"Hop {hop_num}:")
        baseline_link = np.mean(hop_analysis[hop_num]['baseline']['link_score'])
        ablation_link = np.mean(hop_analysis[hop_num]['ablation']['link_score'])
        report.append(f"  Link Score - Baseline: {baseline_link:.4f}, Ablation: {ablation_link:.4f}")
        report.append(f"  P_rel      - Baseline: {np.mean(hop_analysis[hop_num]['baseline']['p_rel']):.4f}, "
                     f"Ablation: {np.mean(hop_analysis[hop_num]['ablation']['p_rel']):.4f}")
        report.append(f"  P_entail   - Baseline: {np.mean(hop_analysis[hop_num]['baseline']['p_entail']):.4f}, "
                     f"Ablation: {np.mean(hop_analysis[hop_num]['ablation']['p_entail']):.4f}")
        report.append("")

    report.append("=" * 80)

    # Write to file
    output_file = output_dir / 'analysis_report.txt'
    with open(output_file, 'w') as f:
        f.write('\n'.join(report))

    print(f"Saved analysis report to {output_file}")

    # Also print to console
    print("\n" + "\n".join(report))


def save_detailed_csv(stats, doc_impacts, answer_stats, output_dir):
    """Save detailed results to CSV for further analysis."""
    # GCT drops CSV
    drops_df = pd.DataFrame(stats['gct_drops'])
    drops_file = output_dir / 'gct_drops.csv'
    drops_df.to_csv(drops_file, index=False)
    print(f"Saved GCT drops to {drops_file}")

    # Document impacts CSV
    impacts_df = pd.DataFrame(doc_impacts)
    impacts_file = output_dir / 'document_impacts.csv'
    impacts_df.to_csv(impacts_file, index=False)
    print(f"Saved document impacts to {impacts_file}")

    # Answer consistency CSV
    # Flatten the per_sample data for CSV
    consistency_rows = []
    for sample_stat in answer_stats['per_sample']:
        for ablation in sample_stat['ablations']:
            consistency_rows.append({
                'sample': sample_stat['sample'],
                'question': sample_stat['question'],
                'gold_answer': sample_stat['gold_answer'],
                'baseline_answer': sample_stat['baseline_answer'],
                'baseline_correct': sample_stat.get('baseline_correct', False),
                'removed_doc': ablation['removed_doc'],
                'ablation_answer': ablation['ablation_answer'],
                'matches_baseline': ablation['matches_baseline'],
                'ablation_correct': ablation.get('correct', False)
            })

    consistency_df = pd.DataFrame(consistency_rows)
    consistency_file = output_dir / 'answer_consistency.csv'
    consistency_df.to_csv(consistency_file, index=False)
    print(f"Saved answer consistency to {consistency_file}")


def main(results_dir, output_dir=None):
    """Main analysis function."""
    results_dir = Path(results_dir)

    if output_dir is None:
        output_dir = results_dir / 'analysis'
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(exist_ok=True)

    print("=" * 80)
    print("ABLATION STUDY RESULTS ANALYZER")
    print("=" * 80)
    print(f"Results directory: {results_dir}")
    print(f"Output directory: {output_dir}")
    print()

    # Load results
    print("Loading results...")
    samples = load_ablation_results(results_dir)
    print()

    # Calculate statistics
    print("Calculating statistics...")
    stats = calculate_overall_statistics(samples)
    doc_impacts = analyze_document_importance(samples)
    hop_analysis = analyze_hop_performance(samples)
    answer_stats = analyze_answer_consistency(samples)
    print()

    # Generate visualizations
    print("Generating visualizations...")
    plot_gct_comparison(stats, output_dir)
    plot_metric_breakdown(stats, output_dir)
    plot_hop_analysis(hop_analysis, output_dir)
    plot_answer_consistency(answer_stats, output_dir)
    plot_top_impactful_docs(doc_impacts, output_dir)
    print()

    # Save detailed data
    print("Saving detailed data...")
    save_detailed_csv(stats, doc_impacts, answer_stats, output_dir)
    print()

    # Generate summary report
    print("Generating summary report...")
    generate_summary_report(stats, doc_impacts, hop_analysis, answer_stats, output_dir)
    print()

    print("=" * 80)
    print("ANALYSIS COMPLETE")
    print(f"All outputs saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python analyze_ablation_results.py <results_directory> [output_directory]")
        print("\nExample:")
        print("  python analyze_ablation_results.py ablation_results_20251016_150734/")
        sys.exit(1)

    results_dir = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None

    main(results_dir, output_dir)
