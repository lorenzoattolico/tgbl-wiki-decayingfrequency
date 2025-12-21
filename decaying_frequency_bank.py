"""
DecayingFrequencyBank: Frequency-Weighted Temporal Decay

Integrates frequency and recency by summing exponential decay across ALL past interactions.

Key Innovation:
- RecencyBank: Uses LAST interaction only -> 1/(1+Δt)
- EdgeBank: Counts interactions in window -> binary in/out
- DecayingFrequencyBank: Sums ALL interactions with exponential decay -> continuous frequency+recency

Formula:
score(u,v,t) = Σ exp(-λ × Δt_i) for all past (u,v) interactions

Where:
- λ (lambda) controls decay rate
- Δt_i = t - t_i (time since i-th interaction)

Intuition:
- Recent + frequent edits -> HIGH score
- Recent but rare -> MEDIUM score  
- Old but frequent -> LOW score
- Old and rare -> VERY LOW score

NO FALLBACK: Every query uses exponential decay sum (even if zero).

Author: Lorenzo Domenico Attolico
Course: Special Lectures in Mathematical Informatics II, University of Tokyo
Dataset: tgbl-wiki from Temporal Graph Benchmark
"""

import numpy as np
from collections import defaultdict


class DecayingFrequencyBank:
    """
    Frequency-weighted temporal decay for link prediction.
    
    Core Hypothesis:
        Best predictions combine BOTH frequency and recency.
        A page edited frequently AND recently should score highest.
    
    Method:
        Instead of using only the last interaction (RecencyBank) or
        counting in a binary window (EdgeBank), we sum exponential
        decay across ALL past interactions:
        
        score = Σ exp(-λ × (t - t_i))
        
        This naturally weights:
        - Recent interactions more (small Δt -> exp(0) = 1)
        - Old interactions less (large Δt -> exp(-∞) = 0)
        - Frequent interactions accumulate higher scores
    
    Advantages:
        1. NO arbitrary window threshold (continuous)
        2. NO fallback logic (always uses history)
        3. Captures frequency implicitly (sum over all)
        4. Captures recency implicitly (exponential decay)
    
    Parameters:
        decay_rate (λ): Controls how fast past interactions decay
            - Small λ (e.g., 10^-6): slow decay, long memory
            - Large λ (e.g., 10^-3): fast decay, short memory
    
    Attributes:
        interactions: (user, page) -> list of timestamps
        decay_rate: λ parameter for exponential decay
    """
    
    def __init__(self, decay_rate=0.00001):
        """
        Initialize DecayingFrequencyBank.
        
        Args:
            decay_rate: Lambda parameter for exponential decay
                       Default: 10^-5 (moderate decay over ~100k seconds = ~1 day)
        """
        # Store ALL interactions (not just last)
        # Structure: interactions[user][page] = [t1, t2, t3, ...]
        self.interactions = defaultdict(lambda: defaultdict(list))
        
        # Decay rate parameter
        self.decay_rate = decay_rate
        
        # Statistics
        self.num_updates = 0
    
    def update(self, source, destination, timestamp):
        """
        Update the model with a new interaction.
        
        Stores ALL interactions (not just the most recent).
        
        Args:
            source: Source node (user)
            destination: Destination node (page)
            timestamp: Interaction timestamp
        """
        self.interactions[source][destination].append(timestamp)
        self.num_updates += 1
    
    def score_one(self, source, destination, timestamp):
        """
        Score a single (source, destination, timestamp) query.
        
        NO FALLBACK: Always computes exponential decay sum.
        
        Formula:
            score = Σ exp(-λ × Δt_i)
            
        Where sum is over ALL past interactions between source and destination.
        
        Special cases:
            - No history: score = 0 (sum of empty set)
            - One interaction: score = exp(-λ × Δt)
            - Multiple interactions: score = sum of all decays
        
        Args:
            source: Source node (user)
            destination: Destination node (page to score)
            timestamp: Query timestamp
            
        Returns:
            float: Frequency-weighted temporal score
        """
        # Get all past interactions for this (source, destination) pair
        if source not in self.interactions:
            # User never seen before
            return 0.0
        
        if destination not in self.interactions[source]:
            # User never interacted with this destination
            return 0.0
        
        past_timestamps = self.interactions[source][destination]
        
        # Sum exponential decay across ALL past interactions
        score = 0.0
        for past_ts in past_timestamps:
            delta_t = float(timestamp) - float(past_ts)
            
            # Exponential decay: exp(-λ × Δt)
            # As Δt increases, exp(-λΔt) -> 0
            # As Δt -> 0, exp(-λΔt) -> 1
            decay = np.exp(-self.decay_rate * delta_t)
            score += decay
        
        return score
    
    def score_batch(self, sources, destinations, timestamps):
        """
        Score a batch of queries.
        
        Args:
            sources: Array of source nodes
            destinations: Array of destination nodes
            timestamps: Array of timestamps
            
        Returns:
            np.ndarray: Array of scores
        """
        scores = np.zeros(len(sources), dtype=np.float32)
        
        for i in range(len(sources)):
            scores[i] = self.score_one(
                int(sources[i]),
                int(destinations[i]),
                int(timestamps[i])
            )
        
        return scores
    
    def get_statistics(self):
        """
        Get model statistics.
        
        Returns:
            dict: Statistics about model state
        """
        num_users = len(self.interactions)
        
        # Count total (user, page) pairs
        num_pairs = 0
        total_interactions = 0
        max_interactions_per_pair = 0
        
        for user in self.interactions:
            for page in self.interactions[user]:
                num_pairs += 1
                count = len(self.interactions[user][page])
                total_interactions += count
                max_interactions_per_pair = max(max_interactions_per_pair, count)
        
        avg_interactions_per_pair = total_interactions / num_pairs if num_pairs > 0 else 0
        
        return {
            'num_sources': num_users,
            'num_pairs': num_pairs,
            'num_updates': self.num_updates,
            'total_interactions_stored': total_interactions,
            'avg_interactions_per_pair': avg_interactions_per_pair,
            'max_interactions_per_pair': max_interactions_per_pair,
            'decay_rate': self.decay_rate,
            'decay_rate_scientific': f'{self.decay_rate:.2e}',
        }
