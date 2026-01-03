"""
DecayingFrequencyBank: Complete Analysis Pipeline
Generates all results and figures for the report.

Author: Lorenzo Domenico Attolico
Course: Special Lectures in Mathematical Informatics II
University of Tokyo
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
from collections import Counter, defaultdict

from tgb.linkproppred.dataset import LinkPropPredDataset
from tgb.linkproppred.evaluate import Evaluator

from recency_bank import RecencyBank
from decaying_frequency_bank import DecayingFrequencyBank


# Create output directories
FIGURES_DIR = "figures"
RESULTS_DIR = "results"
Path(FIGURES_DIR).mkdir(exist_ok=True)
Path(RESULTS_DIR).mkdir(exist_ok=True)


def print_section(title):
    """Print formatted section header."""
    print("\n" + "="*80)
    print(title)
    print("="*80 + "\n")


def load_and_explore_dataset():
    """Load dataset and generate exploration figures."""
    print_section("Loading and Exploring Dataset")
    
    dataset = LinkPropPredDataset(name="tgbl-wiki", root="datasets")
    
    edge_list = dataset.full_data
    sources = edge_list['sources']
    destinations = edge_list['destinations']
    timestamps = edge_list['timestamps']
    
    time_span = timestamps[-1] - timestamps[0]
    days = time_span / 86400
    
    print(f"Dataset: tgbl-wiki")
    print(f"  Nodes: {dataset.num_nodes:,}")
    print(f"  Edges: {dataset.num_edges:,}")
    print(f"  Temporal span: {time_span:,.0f} seconds (~{days:.1f} days)")
    
    # Get splits
    train_mask = dataset.train_mask
    val_mask = dataset.val_mask
    test_mask = dataset.test_mask
    
    train_data = {
        'sources': sources[train_mask],
        'destinations': destinations[train_mask],
        'timestamps': timestamps[train_mask]
    }
    
    val_data = {
        'sources': sources[val_mask],
        'destinations': destinations[val_mask],
        'timestamps': timestamps[val_mask]
    }
    
    test_data = {
        'sources': sources[test_mask],
        'destinations': destinations[test_mask],
        'timestamps': timestamps[test_mask]
    }
    
    print(f"\nSplits:")
    print(f"  Train: {len(train_data['sources']):,} ({len(train_data['sources'])/dataset.num_edges*100:.1f}%)")
    print(f"  Val: {len(val_data['sources']):,} ({len(val_data['sources'])/dataset.num_edges*100:.1f}%)")
    print(f"  Test: {len(test_data['sources']):,} ({len(test_data['sources'])/dataset.num_edges*100:.1f}%)")
    
    # Graph structure
    out_degree = Counter(sources)
    in_degree = Counter(destinations)
    
    out_degrees = list(out_degree.values())
    in_degrees = list(in_degree.values())
    
    print(f"\nGraph Structure:")
    print(f"  Unique users (sources): {len(out_degree):,}")
    print(f"  Unique pages (destinations): {len(in_degree):,}")
    print(f"  Out-degree mean: {np.mean(out_degrees):.2f}")
    print(f"  In-degree mean: {np.mean(in_degrees):.2f}")
    
    print(f"\nDetailed Statistics:")
    
    # Convert to numpy arrays for calculations
    out_degrees_array = np.array(out_degrees)
    in_degrees_array = np.array(in_degrees)
    
    # Out-degree statistics
    print(f"\n  Out-degree (edits per user):")
    print(f"    Range: {out_degrees_array.min()}--{out_degrees_array.max()}")
    print(f"    Mean: {out_degrees_array.mean():.2f}")
    print(f"    Median: {np.median(out_degrees_array):.0f}")
    print(f"    Std: {out_degrees_array.std():.2f}")
    
    # In-degree statistics
    print(f"\n  In-degree (edits per page):")
    print(f"    Range: {in_degrees_array.min()}--{in_degrees_array.max()}")
    print(f"    Mean: {in_degrees_array.mean():.2f}")
    print(f"    Median: {np.median(in_degrees_array):.0f}")
    print(f"    Std: {in_degrees_array.std():.2f}")
    
    # Power-law analysis
    sorted_degrees = np.sort(out_degrees_array)[::-1]
    total_edits = sorted_degrees.sum()
    
    print(f"\n  Power-law analysis:")
    for pct in [5, 10, 20]:
        n_users = int(len(sorted_degrees) * (pct / 100))
        top_edits = sorted_degrees[:n_users].sum()
        percentage = (top_edits / total_edits) * 100
        print(f"    Top {pct:2d}% users ({n_users:,}) generate {percentage:.1f}% of edits")
    
    # Interaction frequency (from training data)
    pair_counter = Counter()
    for src, dst in zip(train_data['sources'], train_data['destinations']):
        pair_counter[(src, dst)] += 1
    
    frequencies = np.array(list(pair_counter.values()))
    print(f"\n  Interaction frequency (training pairs):")
    print(f"    Unique (user, page) pairs: {len(frequencies):,}")
    print(f"    Mean interactions per pair: {frequencies.mean():.2f}")
    print(f"    Max interactions per pair: {frequencies.max()}")
    print(f"    Median interactions per pair: {np.median(frequencies):.0f}")
    
    # Prior interactions in validation and test
    train_pairs = set(pair_counter.keys())
    
    val_pairs = [(src, dst) for src, dst in 
                 zip(val_data['sources'], val_data['destinations'])]
    val_with_prior = sum(1 for p in val_pairs if p in train_pairs)
    val_pct = (val_with_prior / len(val_pairs)) * 100
    
    test_pairs = [(src, dst) for src, dst in 
                  zip(test_data['sources'], test_data['destinations'])]
    test_with_prior = sum(1 for p in test_pairs if p in train_pairs)
    test_pct = (test_with_prior / len(test_pairs)) * 100
    
    print(f"\n  Prior interactions:")
    print(f"    Validation: {val_pct:.1f}% have prior training interactions")
    print(f"    Test: {test_pct:.1f}% have prior training interactions")
    
    # Temporal gaps
    min_train = np.min(train_data['timestamps'])
    max_train = np.max(train_data['timestamps'])
    min_val = np.min(val_data['timestamps'])
    max_val = np.max(val_data['timestamps'])
    min_test = np.min(test_data['timestamps'])
    max_test = np.max(test_data['timestamps'])
    
    gap_train_val = min_val - max_train
    gap_val_test = min_test - max_val
    gap_train_test = min_test - max_train
    
    print(f"\n  Temporal gaps:")
    print(f"    Train→Val: {gap_train_val:,} sec ({gap_train_val/86400:.3f} days)")
    print(f"    Val→Test: {gap_val_test:,} sec ({gap_val_test/86400:.3f} days)")
    print(f"    Train→Test: {gap_train_test:,} sec ({gap_train_test/86400:.2f} days)")
    
    
    # Figure 1: Degree distributions
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    axes[0].hist(out_degrees, bins=50, color='#3498db', edgecolor='black', alpha=0.7)
    axes[0].set_yscale('log')
    axes[0].set_xlabel('Out-degree (edits per user)', fontsize=11)
    axes[0].set_ylabel('Frequency', fontsize=11)
    axes[0].set_title('Out-degree Distribution', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].hist(in_degrees, bins=50, color='#e74c3c', edgecolor='black', alpha=0.7)
    axes[1].set_yscale('log')
    axes[1].set_xlabel('In-degree (edits per page)', fontsize=11)
    axes[1].set_ylabel('Frequency', fontsize=11)
    axes[1].set_title('In-degree Distribution', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/degree_distribution.pdf", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Created: degree_distribution.pdf")
    
    # Figure 2: Temporal activity
    window_size = 86400  # 1 day bins
    bins = int((timestamps[-1] - timestamps[0]) / window_size) + 1
    counts, edges = np.histogram(timestamps, bins=bins)
    
    plt.figure(figsize=(8, 4))
    plt.plot(edges[:-1], counts, linewidth=1.5, color='#2c3e50')
    plt.axvline(train_data['timestamps'][-1], color='red', linestyle='--', 
                linewidth=2, label='Train/Val', alpha=0.7)
    plt.axvline(val_data['timestamps'][-1], color='green', linestyle='--',
                linewidth=2, label='Val/Test', alpha=0.7)
    plt.xlabel('Time', fontsize=11)
    plt.ylabel('Number of Edges', fontsize=11)
    plt.title('Temporal Activity Pattern', fontsize=12, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/temporal_activity.pdf", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Created: temporal_activity.pdf")
    
    return {
        'dataset': dataset,
        'train_data': train_data,
        'val_data': val_data,
        'test_data': test_data,
        'out_degree': out_degree,
    }


def train_and_evaluate_models(data_dict):
    """Train RecencyBank and DecayingFrequencyBank, evaluate both."""
    print_section("Training and Evaluating Models")
    
    train_data = data_dict['train_data']
    val_data = data_dict['val_data']
    test_data = data_dict['test_data']
    dataset = data_dict['dataset']
    
    # Train RecencyBank
    print("Training RecencyBank...")
    recency_bank = RecencyBank()
    
    order = np.argsort(train_data['timestamps'], kind='mergesort')
    for idx in order:
        src = train_data['sources'][idx]
        dst = train_data['destinations'][idx]
        ts = train_data['timestamps'][idx]
        recency_bank.update(src, dst, ts)
    
    print(f"  Trained on {len(train_data['sources']):,} edges")
    
    # Train DecayingFrequencyBank (best lambda from ablation)
    print("\nTraining DecayingFrequencyBank (lambda=10^-5)...")
    decaying_bank = DecayingFrequencyBank(decay_rate=1e-5)
    
    for idx in order:
        src = train_data['sources'][idx]
        dst = train_data['destinations'][idx]
        ts = train_data['timestamps'][idx]
        decaying_bank.update(src, dst, ts)
    
    stats = decaying_bank.get_statistics()
    print(f"  Trained on {stats['num_updates']:,} edges")
    print(f"  Decay rate: {stats['decay_rate_scientific']}")
    
    # Load negative samples
    dataset.load_val_ns()
    dataset.load_test_ns()
    
    val_neg_samples = dataset.ns_sampler.eval_set.get('val')
    test_neg_samples = dataset.ns_sampler.eval_set.get('test')
    
    # Evaluate both models
    print("\nEvaluating RecencyBank...")
    recency_val = evaluate_model(val_data, val_neg_samples, recency_bank, "validation")
    recency_test = evaluate_model(test_data, test_neg_samples, recency_bank, "test")
    
    print("\nEvaluating DecayingFrequencyBank...")
    decaying_val = evaluate_model(val_data, val_neg_samples, decaying_bank, "validation")
    decaying_test = evaluate_model(test_data, test_neg_samples, decaying_bank, "test")
    
    # Summary
    print_section("Results Summary")
    print("RecencyBank:")
    print(f"  Validation MRR: {recency_val['metrics']['mrr']:.4f}")
    print(f"  Test MRR: {recency_test['metrics']['mrr']:.4f}")
    
    print("\nDecayingFrequencyBank (lambda=10^-5):")
    print(f"  Validation MRR: {decaying_val['metrics']['mrr']:.4f}")
    print(f"  Test MRR: {decaying_test['metrics']['mrr']:.4f}")
    
    improvement = ((decaying_test['metrics']['mrr'] - recency_test['metrics']['mrr']) 
                   / recency_test['metrics']['mrr'] * 100)
    print(f"\n  Improvement: {improvement:+.2f}%")
    
    # Save results
    results = {
        'RecencyBank': {
            'validation_mrr': float(recency_val['metrics']['mrr']),
            'test_mrr': float(recency_test['metrics']['mrr']),
        },
        'DecayingFrequencyBank': {
            'lambda': 1e-5,
            'validation_mrr': float(decaying_val['metrics']['mrr']),
            'test_mrr': float(decaying_test['metrics']['mrr']),
            'improvement_pct': float(improvement),
        }
    }
    
    with open(f"{RESULTS_DIR}/results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def evaluate_model(data, neg_samples, model, split_name="test"):
    """Evaluate model on given split."""
    sources = data['sources']
    destinations = data['destinations']
    timestamps = data['timestamps']
    
    y_pred_pos = []
    y_pred_neg = []
    matched = 0
    
    for i in range(len(sources)):
        src = sources[i]
        dst = destinations[i]
        ts = timestamps[i]
        
        query_key = (src, dst, ts)
        if query_key not in neg_samples:
            continue
        
        neg_dsts = neg_samples[query_key]
        matched += 1
        
        # Score positive
        pos_score = model.score_one(src, dst, ts)
        y_pred_pos.append(pos_score)
        
        # Score negatives
        neg_scores = model.score_batch(
            np.full(len(neg_dsts), src, dtype=np.int64),
            np.array(neg_dsts, dtype=np.int64),
            np.full(len(neg_dsts), ts, dtype=np.int64)
        )
        y_pred_neg.append(neg_scores)
        
        if (i + 1) % 5000 == 0:
            print(f"    Processed {i+1}/{len(sources)} queries...")
    
    # Convert to arrays
    y_pred_pos = np.array(y_pred_pos, dtype=np.float64)
    
    max_len = max(len(negs) for negs in y_pred_neg)
    y_pred_neg_array = np.zeros((len(y_pred_neg), max_len), dtype=np.float64)
    
    for i, negs in enumerate(y_pred_neg):
        y_pred_neg_array[i, :len(negs)] = negs
    
    # Evaluate
    evaluator = Evaluator(name="tgbl-wiki")
    
    input_dict = {
        'y_pred_pos': y_pred_pos,
        'y_pred_neg': y_pred_neg_array,
        'eval_metric': ['mrr', 'hits@']
    }
    
    metrics = evaluator.eval(input_dict)
    
    return {'metrics': metrics, 'matched': matched}


def create_leaderboard_figure():
    """Create leaderboard comparison figure."""
    print_section("Creating Leaderboard Comparison")
    
    # Leaderboard data (from TGB)
    leaderboard_data = {
        'TPNet': {'mrr': 0.827, 'type': 'GNN'},
        'HyperEvent': {'mrr': 0.810, 'type': 'GNN'},
        'DyGFormer': {'mrr': 0.798, 'type': 'Transformer'},
        'NAT': {'mrr': 0.749, 'type': 'GNN'},
        'Base3': {'mrr': 0.743, 'type': 'Heuristic'},
        'EdgeBank(tw)': {'mrr': 0.571, 'type': 'Heuristic'},
        'EdgeBank(unlimited)': {'mrr': 0.495, 'type': 'Heuristic'},
        'DecayingFrequencyBank': {'mrr': 0.478, 'type': 'Heuristic (Ours)'},
        'RecencyBank': {'mrr': 0.473, 'type': 'Heuristic'},
    }
    
    # Sort by MRR
    sorted_methods = sorted(leaderboard_data.items(), key=lambda x: -x[1]['mrr'])
    
    # Colors by type
    colors = {
        'GNN': '#3498db',
        'Transformer': '#9b59b6',
        'Heuristic': '#95a5a6',
        'Heuristic (Ours)': '#e74c3c'
    }
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    methods = [m[0] for m in sorted_methods]
    mrrs = [m[1]['mrr'] for m in sorted_methods]
    bar_colors = [colors[m[1]['type']] for m in sorted_methods]
    
    y_pos = np.arange(len(methods))
    bars = ax.barh(y_pos, mrrs, color=bar_colors, edgecolor='black', linewidth=1.2)
    
    # Highlight our method
    for i, method in enumerate(methods):
        if 'Decaying' in method:
            bars[i].set_edgecolor('red')
            bars[i].set_linewidth(2.5)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods, fontsize=10)
    ax.set_xlabel('MRR (Mean Reciprocal Rank)', fontsize=11)
    ax.set_title('tgbl-wiki Leaderboard Comparison', fontsize=12, fontweight='bold')
    ax.set_xlim(0, 0.95)
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add values
    for i, (bar, mrr) in enumerate(zip(bars, mrrs)):
        ax.text(mrr + 0.015, bar.get_y() + bar.get_height()/2, 
                f'{mrr:.3f}', va='center', fontsize=9)
    
    # Legend 
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=colors['Heuristic (Ours)'], edgecolor='red', linewidth=2, label='Our Method'),
        Patch(facecolor=colors['GNN'], edgecolor='black', label='GNN'),
        Patch(facecolor=colors['Transformer'], edgecolor='black', label='Transformer'),
        Patch(facecolor=colors['Heuristic'], edgecolor='black', label='Heuristic'),
    ]
    ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/leaderboard_comparison.pdf", dpi=300, bbox_inches='tight')
    plt.close()
    print("  Created: leaderboard_comparison.pdf")


def create_ablation_figure():
    """Create decay rate ablation study figure."""
    print_section("Creating Ablation Study Figure")
    
    # Ablation results (from experiments)
    lambdas = ['10^-6', '10^-5', '10^-4']
    val_mrrs = [0.5272, 0.5421, 0.5368]
    test_mrrs = [0.4777, 0.4782, 0.4788]
    
    x = np.arange(len(lambdas))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    bars1 = ax.bar(x - width/2, val_mrrs, width, label='Validation', 
                   color='#3498db', edgecolor='black', linewidth=1.2)
    bars2 = ax.bar(x + width/2, test_mrrs, width, label='Test',
                   color='#e74c3c', edgecolor='black', linewidth=1.2)
    
    # Highlight best
    bars1[1].set_edgecolor('green')
    bars1[1].set_linewidth(2.5)
    bars2[1].set_edgecolor('green')
    bars2[1].set_linewidth(2.5)
    
    ax.set_xlabel('Decay Rate (lambda)', fontsize=11)
    ax.set_ylabel('MRR', fontsize=11)
    ax.set_title('Decay Rate Ablation Study', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(lambdas, fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add values
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/ablation_study.pdf", dpi=300, bbox_inches='tight')
    plt.close()
    print("  Created: ablation_study.pdf")


def main():
    """Main analysis pipeline."""
    print("\n" + "="*80)
    print("DECAYINGFREQUENCYBANK: COMPLETE ANALYSIS")
    print("="*80)
    
    # 1. Load dataset and create exploration figures
    data_dict = load_and_explore_dataset()
    
    # 2. Train and evaluate models
    results = train_and_evaluate_models(data_dict)
    
    # 3. Create leaderboard comparison
    create_leaderboard_figure()
    
    # 4. Create ablation study figure
    create_ablation_figure()
    
    print_section("Analysis Complete")
    print(f"All figures saved to: {FIGURES_DIR}/")
    print(f"Results saved to: {RESULTS_DIR}/results.json")
    print("\nFigures created:")
    print("  - degree_distribution.pdf")
    print("  - temporal_activity.pdf")
    print("  - leaderboard_comparison.pdf")
    print("  - ablation_study.pdf")


if __name__ == "__main__":
    main()