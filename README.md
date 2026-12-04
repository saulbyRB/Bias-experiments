# Scarce and Imbalanced Data: Effects on the Accuracy and Fairness of Face Classifiers

An empirical study on [FairFace](https://huggingface.co/datasets/HuggingFaceM4/FairFace) of how the **size** and **balance** of the adaptation data affect the performance of a pretrained face classifier and the disparity of that performance across demographic groups.

**Author:** Saúl de los Reyes Pérez-Cejuela

| Notebook | Language |
|---|---|
| [`fairface_data_imbalance_EN.ipynb`](fairface_data_imbalance_EN.ipynb) | English |
| [`fairface_data_imbalance_ES.ipynb`](fairface_data_imbalance_ES.ipynb) | Spanish |

Both notebooks contain identical code; only the text, comments and printed messages are translated.

## Research questions

- How do overall and per-group accuracy change as the adaptation set shrinks?
- How much does balancing through data augmentation help to close the gaps between groups?
- How does full fine-tuning compare with a few-shot strategy (linear probe) when data is scarce?

## Experimental design

A ResNet34 pretrained on ImageNet is adapted to predict race (7 classes) under nine data configurations, all drawn from a training pool that shares no images with the validation and test sets:

| Experiments | Data | Strategy | Size |
|---|---|---|---|
| E1–E3 | Imbalanced (majority group 5× each other race × gender group) | Full fine-tuning | 6,000 / 12,000 / 16,000 |
| E4–E6 | Balanced by race × gender | Linear probe | 200 / 400 / 800 per group |
| E7–E9 | E1–E3 rebalanced with augmented copies of minority groups | Full fine-tuning | 6,000 / 12,000 / 16,000 |

All models are evaluated on the same independent test set balanced by race and gender (7,000 images). Disparity is measured with per-race accuracy, the gap between the best and worst race, worst-group accuracy and the share of predictions assigned to each race.

## Main results

| Exp. | Accuracy | Macro-F1 | Accuracy gap between races | % *White* predictions (neutral: 14.3 %) |
|:--|--:|--:|--:|--:|
| E1 | 0.508 | 0.491 | 0.501 | 25 % |
| E2 | 0.562 | 0.556 | 0.459 | 24 % |
| E3 | 0.528 | 0.521 | 0.635 | 38 % |
| E4 | 0.303 | 0.282 | 0.508 | 13 % |
| E5 | 0.336 | 0.307 | 0.594 | 23 % |
| E6 | 0.351 | 0.350 | 0.299 | 24 % |
| E7 | 0.521 | 0.509 | 0.465 | 15 % |
| E8 | 0.549 | 0.550 | 0.349 | 17 % |
| E9 | **0.594** | **0.585** | 0.465 | 17 % |

- **Balance matters more than size.** At equal size, the balanced subsets reduce the gap between races in all three pairs (E1→E7, E2→E8, E3→E9). Adding data without correcting the imbalance does not reduce disparity: the largest imbalanced subset (E3) has the largest gap.
- **Imbalance shows up as over-prediction of the majority class.** Models trained on imbalanced data assign the *White* class to 24–38 % of a balanced test set; after rebalancing this drops to 15–17 %.
- **Balancing is necessary but not sufficient.** E9 achieves the best overall performance, but *Latino_Hispanic* remains the worst-classified group (≈ 0.25).
- **A linear probe is not a viable alternative here.** Freezing the ImageNet backbone yields the lowest performance at every size.

These results come from a single seed and three epochs per model; differences of 1–3 points should not be considered conclusive. See the conclusions section of the notebooks for the full analysis, hypothesis testing and limitations.

## Running the notebooks

Requirements: Python 3.11, a CUDA-capable GPU (results were obtained on an RTX 3050 Ti, 4 GB) and the following packages:

```bash
pip install torch torchvision datasets scikit-learn pandas matplotlib seaborn
```

The dataset is downloaded automatically from Hugging Face. Trained weights are stored in `checkpoints/`; with `FORCE_RETRAIN = False` the notebook reuses existing checkpoints and only trains missing experiments. Set it to `True` to retrain everything.

## Ethical note

FairFace's racial categories are a socially constructed, appearance-based classification. Race classification is used here as a testbed to study how the composition of training data translates into performance disparities, not as an application to be deployed.
