# Efficiency study conclusion

Completed 180 runs across 5 seed(s).

Targets (validation): accuracy >= 95.0%, flip <= 2.0%, worst group >= 85.0%, for 2 consecutive epochs.

## rotating

Cycling vs factorial: fastest all-seed validation-qualified budgets 500 vs 1000 images/digit. Median training-time ratio 0.953, image-exposure ratio 0.917, distinct-original ratio 0.971 (below 1 favors cycling). Selected checkpoint test accuracy 90.04% vs 91.34%, flip 4.54% vs 4.04%, worst group 78.40% vs 80.40%.

These settings do not establish simultaneous training-time and exposure savings with comparable selected-checkpoint robustness.

Cycling vs random: fastest all-seed validation-qualified budgets 500 vs 500 images/digit. Median training-time ratio 0.910, image-exposure ratio 0.917, distinct-original ratio 0.988 (below 1 favors cycling). Selected checkpoint test accuracy 90.04% vs 90.84%, flip 4.54% vs 4.43%, worst group 78.40% vs 80.00%.

Descriptive evidence of fewer exposures and lower training time with comparable selected-checkpoint test robustness under these settings. Confirm with independent runs.

Cycling vs shared_sparse: fastest all-seed validation-qualified budgets 500 vs 500 images/digit. Median training-time ratio 0.919, image-exposure ratio 0.917, distinct-original ratio 0.988 (below 1 favors cycling). Selected checkpoint test accuracy 90.04% vs 90.68%, flip 4.54% vs 4.53%, worst group 78.40% vs 79.60%.

Descriptive evidence of fewer exposures and lower training time with comparable selected-checkpoint test robustness under these settings. Confirm with independent runs.

## fixed_subset

Cycling vs factorial: fastest all-seed validation-qualified budgets 1000 vs 1000 images/digit. Median training-time ratio 0.868, image-exposure ratio 0.833, distinct-original ratio 1.000 (below 1 favors cycling). Selected checkpoint test accuracy 91.48% vs 90.92%, flip 4.27% vs 3.97%, worst group 80.80% vs 80.00%.

Descriptive evidence of fewer exposures and lower training time with comparable selected-checkpoint test robustness under these settings. Confirm with independent runs.

Cycling vs random: fastest all-seed validation-qualified budgets 1000 vs 1000 images/digit. Median training-time ratio 0.751, image-exposure ratio 0.714, distinct-original ratio 1.000 (below 1 favors cycling). Selected checkpoint test accuracy 91.48% vs 91.82%, flip 4.27% vs 4.04%, worst group 80.80% vs 80.80%.

Descriptive evidence of fewer exposures and lower training time with comparable selected-checkpoint test robustness under these settings. Confirm with independent runs.

Cycling vs shared_sparse: fastest all-seed validation-qualified budgets 1000 vs 1000 images/digit. Median training-time ratio 0.880, image-exposure ratio 0.833, distinct-original ratio 1.000 (below 1 favors cycling). Selected checkpoint test accuracy 91.48% vs 90.96%, flip 4.27% vs 4.44%, worst group 80.80% vs 78.80%.

Descriptive evidence of fewer exposures and lower training time with comparable selected-checkpoint test robustness under these settings. Confirm with independent runs.

Limitations: checkpoint granularity varies with epoch size; one architecture, synthetic backgrounds, one writer-partition split and finite seeds. Cost ratios are descriptive. Test comparability uses one-sided practical margins of 1 percentage point for accuracy and flip rate and 5 points for worst-group accuracy, not a formal equivalence test. The isolated input pipeline benchmark includes iteration and synchronization, and is not the pure augmentation cost during training.