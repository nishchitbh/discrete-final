# Latin squares and shortcut learning in CNNs

This is my discrete mathematics final project. I used Latin squares to control the backgrounds of handwritten digits, then tested how those assignments affected a CNN's predictions.

The idea is simple: a model should recognize a digit from its shape. But if the backgrounds follow a pattern, can the model use that pattern instead? And if I change the pattern every epoch, does it learn to rely less on the background?

I also ran a follow-up experiment to see whether this could reduce the training needed to reach a set of validation targets. That study covers **180 runs across five seeds**, using NIST SD19 digits and four ways of assigning backgrounds.

The results were mixed. Cycling Latin squares gave slightly better average test accuracy than factorial balancing at several budgets, and reached the validation targets sooner in some comparisons. At the same budget and number of epochs, though, the methods took almost the same time to train.

## The idea

Each image combines a real handwritten digit with one of ten background colors and one of ten textures. A Latin square determines which digit goes with each color–texture pair:

$$L_s(c,t) = (c+t+s) \bmod 10.$$

Here, $c$ is the color, $t$ is the texture, and $s$ is the square being used. For a digit $y$, the texture is assigned using:

$$t = (y-c-s) \bmod 10.$$

A single square balances the colors and textures individually, but the **combination of color and texture still tells you the digit**. That leaves a shortcut available to the model.

With cycling, the square changes every epoch. Over ten equally weighted epochs, every digit gets every color–texture pair equally often. That balance follows from the construction. Whether the model actually learns more robust digit features is what the experiment tests.

## What I compared

| Method | How backgrounds are assigned |
| --- | --- |
| Cycling Latin | Each digit gets ten color–texture pairs per epoch. The Latin square changes each epoch. |
| Factorial | Each digit gets all 100 pairs, evenly represented within every epoch. |
| Random | Color and texture are sampled independently. Counts can vary. |
| Shared sparse | Every digit gets the same ten pairs in an epoch, and those pairs change across epochs. This helps check whether any benefit comes from sparse coverage rather than the Latin-square relationship. |

All four methods get the same number of images at a given budget. Factorial spreads those images across more background pairs; it does not create extra training examples.

The original notebook also includes fixed backgrounds and a single fixed Latin square. The tables below come from the follow-up efficiency study.

### Fixed and rotating subsets

I tested two ways of reducing the training data:

- **Fixed subset:** pick a smaller set of original digit images once and reuse it every epoch. Backgrounds can still change.
- **Rotating subset:** pick a new subset from the full training pool each epoch. An image can appear again in a later epoch.

Fixed subsets test what happens with fewer unique examples. Rotating subsets reduce the work per epoch while keeping access to the full pool.

An *image exposure* means one presentation during training, including repeats. For example, 5,000 images used for 20 epochs produce 100,000 exposures. That is different from having 100,000 unique images.

## Setup

| Setting | Value |
| --- | --- |
| Dataset | NIST SD19 digits, 0–9 |
| Training / validation / test | 20,000 / 3,000 / 5,000 images, balanced by digit |
| Writer partitions | Train: `hsf_0,1,2,6,7`; validation: `hsf_3`; test: `hsf_4` |
| Input size | 64 × 64 RGB |
| Model | Three convolution/pooling blocks with 24, 48, and 64 filters; dense 64; dropout 0.2; softmax output |
| Optimizer | Adam, learning rate 0.001 |
| Batch size | 128 |
| Epochs | 20 per run |
| Seeds | 42, 43, 44, 45, 46 |
| Budgets | 100, 200, 500, 1,000, or 2,000 images per digit per epoch |
| Hardware | NVIDIA GeForce RTX 4060 Laptop GPU |
| Software | TensorFlow 2.22.0 on Linux, mixed precision (`mixed_float16`) |

The writer partitions are kept separate before adding backgrounds. For each matched seed and budget, all methods start from the same initialization seed and receive the same original images in each epoch.

At the full budget of 2,000 images per digit, fixed and rotating subsets are identical, so I only ran that setting once. This gives **9 subset/budget settings × 4 methods × 5 seeds = 180 runs**.

## Results

### After 20 epochs

These tables compare cycling with factorial at equal budgets. Accuracy is the mean ± standard deviation across five seeds. Times are mean training times for the complete 20 epochs. The last column counts seeds that reached all validation targets, described below.

#### Rotating subsets

| Images/digit/epoch | Cycling test accuracy | Factorial test accuracy | Cycling time (s) | Factorial time (s) | Validation successes: cycling / factorial |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 100 | 83.14 ± 3.59% | 83.39 ± 2.67% | 3.71 | 3.66 | 0/5 / 0/5 |
| 200 | 89.26 ± 1.01% | 88.86 ± 1.48% | 5.71 | 5.70 | 2/5 / 1/5 |
| 500 | 93.09 ± 0.66% | 92.23 ± 1.24% | 11.59 | 11.51 | 5/5 / 5/5 |
| 1,000 | 95.09 ± 0.42% | 94.75 ± 0.46% | 20.97 | 20.95 | 5/5 / 5/5 |
| 2,000 | 95.82 ± 0.64% | 95.73 ± 0.52% | 39.60 | 39.79 | 5/5 / 5/5 |

At 500 images per digit, cycling finished at **93.09%** average test accuracy versus **92.23%** for factorial. At the full budget, the difference was only **0.09 percentage points**. Training times were very close throughout.

![Rotating subsets: test accuracy, background sensitivity, and training time across budgets](latin_square_results/efficiency_study_9a46bbec8a10/budget_curves_rotating.png)

#### Fixed subsets

| Images/digit/epoch | Cycling test accuracy | Factorial test accuracy | Cycling time (s) | Factorial time (s) | Validation successes: cycling / factorial |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 100 | 83.01 ± 2.24% | 82.42 ± 2.07% | 3.68 | 3.74 | 0/5 / 0/5 |
| 200 | 88.10 ± 1.51% | 87.59 ± 1.43% | 5.74 | 5.75 | 2/5 / 0/5 |
| 500 | 92.50 ± 0.74% | 91.58 ± 0.68% | 11.52 | 11.62 | 5/5 / 5/5 |
| 1,000 | 94.59 ± 0.77% | 94.26 ± 0.63% | 21.06 | 21.00 | 5/5 / 5/5 |

At 500 images per digit, both methods trained on the same 5,000 original images. Cycling reached **92.50%** average test accuracy and factorial reached **91.58%**, with nearly identical training times.

![Fixed subsets: test accuracy, background sensitivity, and training time across budgets](latin_square_results/efficiency_study_9a46bbec8a10/budget_curves_fixed_subset.png)

These figures include all four methods. Each point represents a complete run averaged across seeds; the accuracy error bars show standard deviation. The other panels show prediction flip rate, worst background-group accuracy, and training time.

### How did the other methods do?

Here are all four methods at the full budget of 2,000 images per digit:

| Strategy | Balanced test accuracy | Flip rate ↓ | Worst-group accuracy ↑ | Training time (s) |
| --- | ---: | ---: | ---: | ---: |
| Cycling Latin | 95.82 ± 0.64% | 1.89% | 88.00% | 39.60 |
| Factorial | 95.73 ± 0.52% | 1.83% | 88.00% | 39.79 |
| Random | 95.45 ± 0.71% | 2.10% | 88.00% | 39.45 |
| Shared sparse | 95.98 ± 0.47% | 1.66% | 87.20% | 39.49 |

Shared sparse had the highest mean test accuracy here. Factorial had a slightly lower flip rate than cycling. There wasn't one method that came out ahead on everything.

The **flip rate** measures how often a prediction changes when the same digit is placed on a different background. **Worst-group accuracy** is the lowest accuracy among the 100 color–texture groups, with all digits included in each group.

### Could cycling reach the target sooner?

For this part, a model had to meet all three validation targets for two consecutive epochs:

- At least **95%** balanced accuracy.
- At most **2%** prediction flips after changing the background.
- At least **85%** accuracy in the worst background group.

I recorded the cost at the second qualifying epoch, but still let every run finish all 20 epochs. Checkpoints were selected using validation results, without using test accuracy.

For each method, I then picked the budget with the lowest median training time among settings where **all five seeds** qualified. The full table is in [validation_cost_frontier.csv](latin_square_results/efficiency_study_9a46bbec8a10/validation_cost_frontier.csv).

The clearest comparison was with fixed subsets:

| Method | Images per digit | Median exposures to target | Median training time | Selected-checkpoint test accuracy |
| --- | ---: | ---: | ---: | ---: |
| Cycling Latin | 1,000 | 50,000 | 5.91 s | 91.48% |
| Factorial | 1,000 | 60,000 | 6.81 s | 90.92% |
| Random | 1,000 | 70,000 | 7.87 s | 91.82% |
| Shared sparse | 1,000 | 60,000 | 6.72 s | 90.96% |

Cycling used about **13.2% less training time and 16.7% fewer exposures** than factorial to reach the validation target. Both used the same 10,000 distinct originals. This is a saving in repeated training work, not in the number of unique images needed at these settings.

The rotating comparison was less convincing. Cycling's best qualifying budget used about **4.7% less training time** than factorial's, but its selected checkpoint had **1.30 percentage points lower test accuracy**. Including validation time also reversed the timing advantage: 10.75 s for cycling versus 9.30 s for factorial.

These early checkpoints also fell short of the validation targets on the test set. Validation and test contain different writers, and reaching the validation target did not guarantee the same robustness on test data.

### Progress during training

These plots show validation accuracy against image exposures and training time, along with the flip rate. The dashed lines mark the accuracy and flip targets; a run also needs to pass the worst-group target.

![Rotating subsets: validation progress](latin_square_results/efficiency_study_9a46bbec8a10/learning_cost_rotating.png)

![Fixed subsets: validation progress](latin_square_results/efficiency_study_9a46bbec8a10/learning_cost_fixed_subset.png)

The charts below show how many seeds reached all three targets. Failed runs are included:

| Rotating subsets | Fixed subsets |
| --- | --- |
| ![Rotating target success rates](latin_square_results/efficiency_study_9a46bbec8a10/target_success_rotating.png) | ![Fixed-subset target success rates](latin_square_results/efficiency_study_9a46bbec8a10/target_success_fixed_subset.png) |

<details>
<summary>Training and validation curves from the original experiment</summary>

![Original five-strategy experiment: training and validation accuracy](latin_square_results/study_gpu_mixed_float16/learning_curves.png)

This figure is from the original five-strategy experiment. Each model's training accuracy uses its own background assignments, while validation uses a common balanced set.

</details>

## What I take from this

Cycling looks useful enough to investigate further, especially at intermediate budgets. But these runs don't show a large or consistent speedup, and the full-budget results are close to the simpler controls.

A few limits matter when reading the numbers:

- This is one small CNN, one writer split, and synthetic backgrounds. Five seeds help measure training variation, but don't cover other datasets or architectures.
- Validation happens once per epoch. Changing the budget changes how much work happens between checks, which affects comparisons of the first qualifying checkpoint.
- Worst-group estimates use only 30 validation images or 50 test images per background group.
- The automatic conclusion uses practical comparison margins, not a statistical equivalence test. A separate experiment would be needed to confirm a choice made from these results.

### A note on timing

`train_seconds` includes model setup, image selection, background assignment, dataset construction, and training with streamed rendering. It excludes validation and test inference. `train_plus_validation_seconds` adds validation time, but still excludes test inference, saving, bookkeeping, and the separate pipeline benchmark.

These are wall-clock measurements from the setup above. The shorter time to a validation target should be kept separate from the time taken to train every model for all 20 epochs.

## Running it

The project uses `uv`, Python 3.13, and Linux x86_64. From the repository root:

```bash
uv sync
uv run jupyter notebook
```

Download NIST SD19's `by_class.zip` and place it beside the notebooks, or change the dataset path in the notebook. An extracted `by_class` directory works too.

Open [the efficiency notebook](NIST_Latin_Square_Shortcut_Learning_CUDA_Efficiency.ipynb) and use these settings for the full study:

```python
PROFILE = 'study'
RUN_ORIGINAL_STUDY = False
RUN_EFFICIENCY = True
EFF_PROFILE = 'study'
```

Run the cells in order. Use `EFF_PROFILE = 'pilot'` for a smaller debugging run. The default setup requires a working NVIDIA CUDA installation on Linux or WSL2 and checks GPU convolution and backpropagation before training. `EFF_RESUME = True` reuses completed runs with the same configuration.

The [original notebook](NIST_Latin_Square_Shortcut_Learning_CUDA.ipynb) contains the initial five-strategy comparison.

## Files and results

Everything used here is already in the repository:

| Path | Contents |
| --- | --- |
| `NIST_Latin_Square_Shortcut_Learning_CUDA.ipynb` | Original experiment |
| `NIST_Latin_Square_Shortcut_Learning_CUDA_Efficiency.ipynb` | Efficiency study |
| `latin_square_results/efficiency_study_9a46bbec8a10/` | The 180-run study, including figures and measurements |
| `latin_square_results/study_gpu_mixed_float16/` | Original study results |
| `pyproject.toml`, `uv.lock` | Dependencies and environment |

For the numbers behind the tables, see the [summary](latin_square_results/efficiency_study_9a46bbec8a10/efficiency_summary.csv), [individual runs](latin_square_results/efficiency_study_9a46bbec8a10/efficiency_runs.csv), [epoch history](latin_square_results/efficiency_study_9a46bbec8a10/efficiency_history.csv), and [checkpoint test scores](latin_square_results/efficiency_study_9a46bbec8a10/efficiency_test_scores.csv). The [configuration](latin_square_results/efficiency_study_9a46bbec8a10/config.json) records the settings, and the [generated conclusion](latin_square_results/efficiency_study_9a46bbec8a10/efficiency_conclusion.md) includes the other cost comparisons. Pilot outputs are stored separately.

## References

- [NIST Special Database 19](https://www.nist.gov/srd/nist-special-database-19)
- [Geirhos et al., *Shortcut learning in deep neural networks*](https://doi.org/10.1038/s42256-020-00257-z)
- [TensorFlow input pipelines](https://www.tensorflow.org/guide/data)
- [TensorFlow installation](https://www.tensorflow.org/install/pip)
