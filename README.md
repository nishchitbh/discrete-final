# Mitigating Shortcut Learning in CNNs with Cyclic Latin Squares

An experimental study of combinatorial data augmentation for handwritten digit classification using NIST Special Database 19, TensorFlow/Keras, and NVIDIA CUDA.

Developed as a Discrete Mathematics final project at Dakota State University.

## Overview

Neural networks can achieve high accuracy by exploiting spurious correlations rather than learning the features that actually define a class. This behavior, known as **shortcut learning**, becomes particularly problematic when those correlations change at test time.

This project investigates whether Latin squares can be used to systematically assign background colors and textures to handwritten digits, and whether cycling through these squares reduces reliance on background shortcuts.

The central finding is that balancing individual nuisance factors is not sufficient: their **joint combination** can still encode the target label. Cycling Latin squares removes this dependency across a complete cycle and, in this experiment, substantially improves robustness relative to a single fixed Latin square.

## Results at a glance

The full study consists of 25 independently trained CNNs (five augmentation strategies × five random seeds). All values below are means across the five seeds.

| Training strategy | Balanced test accuracy ↑ | Latin-shifted accuracy ↑ | Worst background group ↑ | Counterfactual flip rate ↓ |
| --- | ---: | ---: | ---: | ---: |
| Fixed background | 10.10% | 10.28% | 10.00% | 98.91% |
| Fixed Latin square | 64.96% | 52.53% | 25.60% | 51.79% |
| **Cyclic Latin squares** | **96.11%** | **96.08%** | 88.00% | **1.64%** |
| Random augmentation | 95.91% | 95.92% | 88.00% | 1.89% |
| Full factorial | 95.87% | 96.02% | **88.40%** | 1.86% |

Compared with a fixed Latin square, cyclic Latin squares improved balanced test accuracy by **31.15 percentage points**, improved worst-group accuracy by **62.40 percentage points**, and reduced counterfactual prediction flips by **50.15 percentage points**.

Cycling also achieved comparable balanced test accuracy to random and factorial augmentation (differences of +0.20 and +0.24 percentage points, respectively). These small differences are descriptive, not evidence of statistical superiority.

![Test robustness across distribution shifts](latin_square_results/study_gpu_mixed_float16/robustness.png)

## Mathematical formulation

Let $Y$ denote the digit class, $C$ the background color, $T$ the texture, and $s$ the Latin-square index. Each takes values in $\{0,1,\ldots,9\}$.

Define the cyclic Latin square

$$L_s(c,t)=(c+t+s)\bmod 10.$$

For an image with label $y$, choose a color $c$ and assign texture

$$t=(y-c-s)\bmod 10.$$

Every digit occurs exactly once in each row and column of a square. With balanced classes and exact assignments, this gives

$$I(Y;C)=I(Y;T)=0.$$

However, for any fixed square, the combination of color and texture uniquely determines the digit:

$$H(Y\mid C,T)=0,\qquad I(Y;C,T)=\log_2(10)\approx3.3219\text{ bits}.$$

A CNN can therefore exploit a joint shortcut even when neither background factor independently reveals the label.

### Cycling the squares

Instead of using $s=0$ throughout training, the cyclic method sets $s=e\bmod 10$, where $e$ is the zero-based epoch index. For any triple $(y,c,t)$, there is exactly one square index satisfying

$$s=(y-c-t)\bmod 10.$$

Across ten equally weighted epochs, each digit is paired with every color–texture combination equally often. Consequently, the pooled assignment distribution satisfies

$$P(Y=y,C=c,T=t)=\frac{1}{1000}=P(Y=y)P(C=c,T=t),$$

and hence

$$I(Y;C,T)=0.$$

This is an exact combinatorial property of the assigned training exposures. The joint dependency still exists **within each individual epoch**, and zero pooled mutual information does not guarantee that a sequentially trained model ignores backgrounds.

## Augmentation strategies

| Strategy | Assignment rule | Background combinations per digit per epoch |
| --- | --- | ---: |
| Fixed background (`fixed`) | Color and texture both equal the digit label | 1 |
| Fixed Latin (`latin_fixed`) | One Latin square, with shuffled assignments | 10 |
| Cyclic Latin (`latin_cycling`) | Latin-square index changes each epoch | 10 |
| Random (`random`) | Independent random color and texture draws | Up to 100 |
| Factorial (`factorial`) | All color–texture combinations equally represented | 100 |

All five methods use the same original images, architecture, optimizer, epoch count, batch size and matched initialization seeds. Each original image receives one background per epoch. Cycling reduces the number of distinct **class–background combinations** per epoch relative to factorial, but does not reduce the number of processed images or optimizer updates in this experiment.

## Experimental setup

The dataset is [NIST Special Database 19](https://www.nist.gov/srd/nist-special-database-19). Only handwritten digits 0–9 are used. Original 128 × 128 images are converted to foreground masks, resized to 64 × 64, and composited over synthetic RGB backgrounds using ten colors and ten deterministic textures.

| Parameter | Study configuration |
| --- | --- |
| Training images | 20,000 (2,000 per digit) |
| Validation images | 3,000 (300 per digit) |
| Test images | 5,000 (500 per digit) |
| Writer partitions | Train: `hsf_0`, `hsf_1`, `hsf_2`, `hsf_6`, `hsf_7`; validation: `hsf_3`; test: `hsf_4` |
| Image size | 64 × 64 × 3 |
| Batch size | 128 |
| Epochs | 20 (two complete Latin-square cycles) |
| Training seeds | 42, 43, 44, 45, 46 |
| Data split seed | 2026 |
| Optimizer | Adam, learning rate 0.001 |
| Framework | TensorFlow 2.22.0 / Keras |
| Hardware | NVIDIA GeForce RTX 4060 Laptop GPU |
| Precision | Mixed float16 |

The writer partitions are separated before augmentation. Identical sampled original images and balanced validation assignments are used across all training strategies. Each model trains for a fixed 20 epochs without early stopping or test-based checkpoint selection.

The CNN uses three convolution/max-pooling blocks (24, 48 and 64 filters), a 64-unit dense layer, dropout of 0.2, and a ten-class softmax output. Training and inference run on CUDA; the input pipeline streams composited batches using `tf.data`.

![Training and validation learning curves](latin_square_results/study_gpu_mixed_float16/learning_curves.png)

## Evaluating shortcut dependence

Standard accuracy alone cannot establish whether a model relies on spurious features. The notebook evaluates every model on the same held-out digits under 11 conditions, including:

- **Balanced:** every color–texture combination occurs equally often per class (primary endpoint).
- **Aligned and shifted backgrounds:** test whether predictions survive a change in the fixed or Latin-square label–background relationship.
- **Counterfactual:** retain the original handwriting while changing its color and texture; measure the percentage of predictions that flip.
- **Novel textures and clean images:** assess generalization to unseen texture functions and white digits on black backgrounds.
- **Background only:** remove the handwriting to assess whether background information alone drives predictions.

The worst-group metric is the minimum accuracy across present color–texture pairs, averaged across seeds. Prediction flips measure background sensitivity, not necessarily the causal mechanism of every individual prediction.

![Shortcut learning diagnostics](latin_square_results/study_gpu_mixed_float16/shortcut_diagnostics.png)

The fixed Latin model scores 99.14% on Latin-aligned backgrounds but drops to 52.53% when the Latin square is shifted. The cyclic model achieves 96.08% on both conditions. This is consistent with substantially reduced reliance on the joint background shortcut.

## Reproduce the experiment

### 1. Set up the environment

The repository's `pyproject.toml` and `uv.lock` target Python 3.13 on Linux x86-64. A compatible NVIDIA driver and CUDA-capable TensorFlow installation are required by default. On Windows, use a compatible Linux environment through WSL2. See the [TensorFlow installation guide](https://www.tensorflow.org/install/pip) for GPU setup.

```bash
git clone --branch main https://github.com/nishchitbh/discrete-final.git
cd discrete-final
uv sync
nvidia-smi
```

### 2. Obtain the dataset

Download the official [by_class.zip](https://s3.amazonaws.com/nist-srd/SD19/by_class.zip) archive and place it in the repository root. The notebook reads selected images directly from the ZIP without requiring full extraction. Alternatively, use an extracted `by_class` directory or set `AUTO_DOWNLOAD = True` in the configuration cell.

### 3. Run the notebook

```bash
uv run jupyter notebook
```

Open [`NIST_Latin_Square_Shortcut_Learning_CUDA.ipynb`](NIST_Latin_Square_Shortcut_Learning_CUDA.ipynb). In the configuration cell, choose a profile:

```python
PROFILE = 'pilot'  # 5 models, 1 seed, 10 epochs; quick sanity check
# PROFILE = 'study'  # 25 models, 5 seeds, 20 epochs; full experiment
```

Restart the kernel and run all cells. The notebook checks GPU convolution and gradient execution before loading the data. Set `REQUIRE_CUDA = False` to explicitly allow CPU fallback, or `USE_MIXED_PRECISION = False` to run in float32. Results and runtime may differ across hardware and software versions.

## Repository contents

| Path | Description |
| --- | --- |
| [`NIST_Latin_Square_Shortcut_Learning_CUDA.ipynb`](NIST_Latin_Square_Shortcut_Learning_CUDA.ipynb) | Complete mathematical analysis, dataset pipeline, training and evaluation |
| [`latin_square_results/pilot_gpu_mixed_float16/`](latin_square_results/pilot_gpu_mixed_float16/) | Single-seed pilot outputs |
| [`latin_square_results/study_gpu_mixed_float16/`](latin_square_results/study_gpu_mixed_float16/) | Full study outputs, model checkpoints and predictions |
| [`pyproject.toml`](pyproject.toml) / [`uv.lock`](uv.lock) | Dependencies and locked environment |

Full-study data are available in [`history.csv`](latin_square_results/study_gpu_mixed_float16/history.csv), [`test_scores.csv`](latin_square_results/study_gpu_mixed_float16/test_scores.csv), [`shortcut_diagnostics.csv`](latin_square_results/study_gpu_mixed_float16/shortcut_diagnostics.csv), [`mutual_information.csv`](latin_square_results/study_gpu_mixed_float16/mutual_information.csv), [`paired_effects_pp.csv`](latin_square_results/study_gpu_mixed_float16/paired_effects_pp.csv), and [`config.json`](latin_square_results/study_gpu_mixed_float16/config.json). See the [generated conclusion](latin_square_results/study_gpu_mixed_float16/conclusion.md) for the original interpretation.

## Limitations and future work

The study uses synthetic backgrounds, a single CNN architecture, one writer-partition split and five training seeds. The results demonstrate reduced shortcut dependence relative to a fixed Latin square under these controlled conditions, not universal robustness or superiority over other augmentation methods. The comparisons are descriptive, not formal significance or equivalence tests.

Although cycling provides complete joint coverage over time using fewer combinations per class in each epoch, this original study does not establish computational savings. The follow-up investigation of data budgets, convergence and computational efficiency is maintained separately in the [`research/computational-efficiency`](https://github.com/nishchitbh/discrete-final/tree/research/computational-efficiency) branch.

## References

- NIST. [Special Database 19 (Second Edition)](https://www.nist.gov/srd/nist-special-database-19) and [user guide](https://s3.amazonaws.com/nist-srd/SD19/sd19_users_guide_edition_2.pdf).
- Geirhos et al. (2020). [Shortcut learning in deep neural networks](https://doi.org/10.1038/s42256-020-00257-z). *Nature Machine Intelligence*.
- TensorFlow. [Input pipelines with tf.data](https://www.tensorflow.org/guide/data).

## Author

Nishchit Bhandari — [GitHub](https://github.com/nishchitbh)
