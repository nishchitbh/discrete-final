# Efficiency study conclusion

Completed 16 runs across 1 seed(s).

Targets (validation): accuracy >= 95.0%, flip <= 2.0%, worst group >= 85.0%, for 2 consecutive epochs.

## rotating

Cycling vs factorial: fastest all-seed validation-qualified budgets 500 vs 2000 images/digit. Median training-time ratio 0.673, image-exposure ratio 0.562, distinct-original ratio 0.924 (below 1 favors cycling). Selected checkpoint test accuracy 88.82% vs 92.56%, flip 4.80% vs 3.64%, worst group 78.00% vs 82.00%.

These settings do not establish simultaneous training-time and exposure savings with comparable selected-checkpoint robustness.

Cycling vs random: fastest all-seed validation-qualified budgets 500 vs 2000 images/digit. Median training-time ratio 0.673, image-exposure ratio 0.562, distinct-original ratio 0.924 (below 1 favors cycling). Selected checkpoint test accuracy 88.82% vs 93.12%, flip 4.80% vs 3.32%, worst group 78.00% vs 84.00%.

These settings do not establish simultaneous training-time and exposure savings with comparable selected-checkpoint robustness.

Cycling vs shared_sparse: fastest all-seed validation-qualified budgets 500 vs 2000 images/digit. Median training-time ratio 0.662, image-exposure ratio 0.562, distinct-original ratio 0.924 (below 1 favors cycling). Selected checkpoint test accuracy 88.82% vs 93.70%, flip 4.80% vs 3.36%, worst group 78.00% vs 82.00%.

These settings do not establish simultaneous training-time and exposure savings with comparable selected-checkpoint robustness.

Limitations: checkpoint granularity varies with epoch size; one architecture, synthetic backgrounds, one writer-partition split and finite seeds. Cost ratios are descriptive. Test comparability uses one-sided practical margins of 1 percentage point for accuracy and flip rate and 5 points for worst-group accuracy, not a formal equivalence test. The isolated input pipeline benchmark includes iteration and synchronization, and is not the pure augmentation cost during training.

Single-seed pilot: do not claim a reproducible research advantage.