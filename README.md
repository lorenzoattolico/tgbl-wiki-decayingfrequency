# DecayingFrequencyBank: Temporal Link Prediction on Wikipedia

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Author:** Lorenzo Domenico Attolico  
**Course:** Special Lectures in Mathematical Informatics II, University of Tokyo  
**Dataset:** [tgbl-wiki](https://tgb.complexdatalab.com/) from Temporal Graph Benchmark

---

## Overview

This repository contains the implementation and analysis of **DecayingFrequencyBank**, a heuristic for temporal link prediction that integrates frequency and recency through exponential decay.

The method addresses Wikipedia page prediction: given an editor's interaction history, predict which page they will modify next. Unlike existing approaches that use only the last interaction (RecencyBank) or binary time windows (EdgeBank), DecayingFrequencyBank sums exponentially decayed contributions from *all* past interactions.

**Key Formula:**
```
score(u,v,t) = Σ exp(-λ × (t - t_i))
```
where the sum is over all past interactions between user `u` and page `v`, and `λ` controls the decay rate.

### Results

- **Test MRR:** 0.4782 (vs RecencyBank's 0.4730, +1.1% improvement)
- **Validation MRR:** 0.5421 (vs RecencyBank's 0.5217, +3.9% improvement)
- **Computation:** Seconds on CPU (vs hours on GPU for neural methods)

### Critical Finding

Analysis of the decay hyperparameter `λ` reveals that values appearing optimal on validation can **catastrophically fail** at test due to temporal gaps between training and inference. With `λ=10^-4`, all scores decay to machine epsilon (~10^-15) across the 4.1-day training-test temporal distance, causing complete signal collapse. This finding has implications for any temporal model using exponential weighting in production systems.

---

## Repository Structure

```
tgbl-wiki-decayingfrequency/
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
├── decaying_frequency_bank.py       # Main implementation
├── recency_bank.py                  # Baseline for comparison
├── run_final_analysis.py            # Complete analysis pipeline
├── figures/                         # Generated figures (created by script)
│   ├── degree_distribution.pdf
│   ├── temporal_activity.pdf
│   ├── leaderboard_comparison.pdf
│   └── ablation_study.pdf
└── results/                         # Numerical results (created by script)
    └── results.json
```

---

## Installation

### Prerequisites
- Python 3.8 or higher
- pip

### Setup

1. **Clone the repository:**
```bash
git clone https://github.com/lorenzoattolico/tgbl-wiki-decayingfrequency.git
cd tgbl-wiki-decayingfrequency
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

The main dependency is the [Temporal Graph Benchmark (TGB)](https://github.com/shenyangHuang/TGB) library, which automatically downloads the tgbl-wiki dataset on first run.

---

## Usage

### Quick Start

Run the complete analysis pipeline:

```bash
python run_final_analysis.py
```

This script will:
1. Download and explore the tgbl-wiki dataset
2. Print detailed statistics for report
3. Train both RecencyBank and DecayingFrequencyBank
4. Evaluate on validation and test sets
5. Generate all figures and save results

**Expected runtime:** ~5-10 minutes on a standard laptop (CPU only)

### Output

After running, you'll find:

**Figures in `figures/`:**
- `degree_distribution.pdf` - In-degree and out-degree distributions
- `temporal_activity.pdf` - Activity patterns over time
- `leaderboard_comparison.pdf` - Comparison with TGB leaderboard methods
- `ablation_study.pdf` - Decay rate sensitivity analysis

**Results in `results/`:**
- `results.json` - Numerical results in JSON format

**Console output includes:**
- Complete dataset statistics (degrees, power-law, temporal gaps)
- Prior interaction analysis (60.6% of test queries have prior training interactions)
- Model performance metrics

### Using the Model

You can use DecayingFrequencyBank in your own code:

```python
from decaying_frequency_bank import DecayingFrequencyBank

# Initialize with decay rate λ=10^-5 (optimal for tgbl-wiki)
model = DecayingFrequencyBank(decay_rate=1e-5)

# Train on interactions
for src, dst, ts in training_data:
    model.update(src, dst, ts)

# Score a query
score = model.score_one(user_id, page_id, query_timestamp)

# Batch scoring
scores = model.score_batch(user_ids, page_ids, timestamps)

# Get statistics
stats = model.get_statistics()
print(f"Stored {stats['total_interactions_stored']} interactions")
```

---

## Methodology

### Core Idea

The method captures two intuitive signals:
- **Recency:** Editors tend to return to recently modified pages
- **Frequency:** Editors revisit pages with sustained engagement

Rather than choosing between these signals or using arbitrary thresholds, exponential decay naturally combines them:
- Recent interactions contribute ~1.0
- Old interactions decay toward 0
- Multiple interactions accumulate

### Advantages

1. **No arbitrary thresholds:** Continuous decay vs binary windows
2. **No fallback logic:** Always uses complete history
3. **Efficient:** O(1) memory per interaction, millisecond queries
4. **Interpretable:** Single parameter λ controls memory length

### Comparison with Baselines

| Method | Validation MRR | Test MRR | Key Feature |
|--------|----------------|----------|-------------|
| RecencyBank | 0.5217 | 0.4730 | Last interaction only |
| **DecayingFrequencyBank** | **0.5421** | **0.4782** | **All interactions with decay** |
| EdgeBank(unlimited) | - | 0.4950 | All interactions in window |
| EdgeBank(tw) | - | 0.5710 | Optimized 4-day window |
| TPNet (GNN) | - | 0.8270 | Learns graph structure |

---

## Key Findings

### 1. Frequency Adds Measurable Signal (+1.1%)

Properly weighted frequency provides gains beyond pure recency, though the improvement is modest. This suggests recency remains the dominant signal for temporal link prediction on Wikipedia.

### 2. The λ=10^-4 Failure Mode

**Critical insight for production systems:**

With fast decay (λ=10^-4, half-life 1.9 hours), the method appears optimal on validation (MRR 0.5368) but catastrophically fails on test (effective MRR from noise). After the 4.1-day training-test temporal distance, all scores decay to ~10^-15.

**Why this matters:**
- Validation queries start 1 second after training
- Test queries occur 4.1 days after training  
- Production systems face similar dynamics: train periodically, serve continuously

**Lesson:** Temporal hyperparameters must account for deployment inference gaps, not just validation protocols. This applies to any model using exponential weighting: attention mechanisms, transformers with positional decay, cache policies, recommender systems.

### 3. Neural Methods Dominate (+72.9%)

GNN-based methods like TPNet achieve 72.9% improvement by learning collaborative patterns unavailable to pair-based heuristics. If user A and user B frequently co-edit, TPNet learns that A's behavior can be informed by B's recent activity. DecayingFrequencyBank only knows individual (u,v) pairs in isolation.

This reveals the ceiling for temporal heuristics on dense graph datasets: structural information matters more than refined temporal weighting.

---

## Dataset: tgbl-wiki

- **Nodes:** 9,227 (8,227 editors, 1,000 pages)
- **Edges:** 157,474 edits over 31 days
- **Splits:** 70% train (110,232), 15% validation (23,621), 15% test (23,621) - chronological

**Degree Statistics:**
- **Out-degree (edits per user):** range 1--1,603, mean 19.14, median 2
- **In-degree (edits per page):** range 84--1,937, mean 157.47, median 119
- **Power-law behavior:** Top 10% of users generate 76% of all edits
- **Prior interactions:** 60.6% of test queries involve user-page pairs seen in training

**Key characteristics:**
- Extreme degree heterogeneity (median 2 vs mean 19.14 for users)
- Bursty non-stationary patterns with irregular spikes
- Dense interactions enabling collaborative filtering approaches
- Strong power-law concentration typical of collaborative editing platforms

**Temporal Structure:**
- Training span: 21.6 days
- Validation span: 4.1 days (starts 1 second after training)
- Test span: 5.3 days (starts 12 seconds after validation)
- Training-to-test temporal distance: 355,648 seconds (4.12 days)

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
