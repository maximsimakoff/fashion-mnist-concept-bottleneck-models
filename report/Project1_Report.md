# Concept Bottleneck Models: Interpretability and Steerability in Fashion-MNIST Classification

## 1. Experimental Setup

We study Concept Bottleneck Models (CBMs) on Fashion-MNIST, comparing
four model variants: a standard baseline classifier, a concept bottleneck
model trained in both joint and independent modes, and a hybrid CBM with
a side-channel pathway under varying dropout. The dataset consists of
60,000 28×28 grayscale images across 10 clothing categories.

We define 8 binary concepts derived deterministically from ground-truth
labels: `is_footwear`, `is_closed_footwear`, `is_footwear_or_bag`,
`has_sleeves`, `has_collar`, `is_long_garment`, `is_outerwear_layer`,
and `is_legwear_or_footwear`. All models share a SmallCNN backbone
producing a 256-dimensional feature vector.

Training uses AdamW with cosine annealing over 30 epochs. The **CBM
joint** variant trains end-to-end with a combined cross-entropy and
binary cross-entropy loss (λ=1.0). The **CBM independent** variant
freezes the concept predictor and trains only the label head. The
**hybrid model** adds a direct image-to-label side channel whose logits
are summed with the concept-based logits, with dropout applied
exclusively to the side channel at p ∈ {0.0, 0.1, 0.3, 0.5, 0.7, 0.9}.

---

## 2. Quantitative Results

### 2.1 Model Performance

| Model | Accuracy | AUROC |
|---|---|---|
| Baseline (x → y) | 0.9300 | 0.9958 |
| CBM Joint (x → c → y) | 0.8294 | 0.9895 |
| CBM Independent (x → c → y) | 0.8306 | 0.9817 |
| Hybrid best (p = 0.1) | 0.9265 | 0.9950 |

### 2.2 Concept Predictor Performance

Macro-average F1: **0.9661**

| Concept | F1 Score |
|---|---|
| is_footwear | 0.9992 |
| is_closed_footwear | 0.9900 |
| is_footwear_or_bag | 0.9976 |
| has_sleeves | 0.9961 |
| has_collar | 0.8864 |
| is_long_garment | 0.9304 |
| is_outerwear_layer | 0.9323 |
| is_legwear_or_footwear | 0.9967 |

The weakest concept is `has_collar` (F1 = **0.886**), which is visually
subtle on Fashion-MNIST due to the low resolution of collar regions.

### 2.3 Hybrid CBM Dropout Sweep

| Dropout p | Accuracy | AUROC | Concept F1 |
|---|---|---|---|
| 0.0 | 0.9222 | 0.9947 | 0.9641 |
| 0.1 | 0.9265 | 0.9950 | 0.9656 |
| 0.3 | 0.9249 | 0.9949 | 0.9650 |
| 0.5 | 0.9251 | 0.9947 | 0.9659 |
| 0.7 | 0.9240 | 0.9946 | 0.9632 |
| 0.9 | 0.9166 | 0.9940 | 0.9454 |

### 2.4 Concept Intervention Ranking

| Rank | Concept | Mean Delta | Flip Rate |
|---|---|---|---|
| 1 | is_closed_footwear | 1.1577 | 0.5950 |
| 2 | is_long_garment | 1.0884 | 0.6742 |
| 3 | is_outerwear_layer | 1.0520 | 0.5696 |
| 4 | is_footwear_or_bag | 1.0097 | 0.6981 |
| 5 | is_legwear_or_footwear | 0.9657 | 0.5415 |
| 6 | has_collar | 0.6854 | 0.2914 |
| 7 | is_footwear | 0.4269 | 0.2412 |
| 8 | has_sleeves | 0.3851 | 0.2459 |

---

## 3. Discussion

### 3.1 Accuracy vs Interpretability

Forcing predictions through the concept bottleneck incurs a cost of
approximately **10 percentage points** in accuracy (**93.0%** baseline vs
**82.9%** CBM joint). This confirms the well-known accuracy-interpretability
tradeoff in CBMs: the bottleneck constrains the model to express its
reasoning through human-defined concepts, which inevitably limits the
information available to the label head.

Notably, the independent and joint training strategies achieve nearly
identical accuracy (**83.06%** vs **82.94%**), suggesting that freezing the
backbone after concept training does not significantly harm label
prediction. The concept representation learned in the first stage is
sufficient for downstream classification without requiring end-to-end
gradient flow — an encouraging result for the modular interpretability
of CBMs.

### 3.2 Accuracy vs Steerability

The hybrid model recovers most of the accuracy lost by the pure CBM
(**92.65%** at p=0.1 vs **93.0%** baseline), while retaining the concept
bottleneck structure. The dropout sweep reveals that accuracy remains
remarkably stable from p=0.0 through p=0.7, declining only at p=0.9.
This stability suggests the model is not heavily reliant on the side
channel — the concept bottleneck carries most of the predictive signal
even at low dropout levels.

The slight accuracy peak at p=0.1 rather than p=0.0 may indicate that
mild regularization of the side channel acts as a beneficial regularizer
during joint training, preventing the model from routing all information
through the side channel and bypassing the bottleneck.

### 3.3 Effect of Side-Channel Dropout

As dropout increases, concept F1 remains stable across all values until
p=0.9, where it drops to **0.9454**. This confirms that the concept
predictor is not destabilized by side-channel dropout — the gradient
signal for concept learning remains intact regardless of side-channel
strength. The degradation at p=0.9 suggests a threshold beyond which
the model struggles to jointly optimize both pathways simultaneously,
as the side channel becomes too unreliable to complement the bottleneck.

### 3.4 Concept Intervention Analysis

The intervention ranking reveals a counterintuitive finding:
`is_closed_footwear` ranks first (mean delta = **1.158**) while `is_footwear`
ranks seventh (delta = **0.427**), despite `is_footwear` being a broader and
seemingly more fundamental concept. This is explained by how the label
head learned to discriminate between fine-grained footwear categories:
the closed/open footwear distinction maps precisely onto the
Sandal vs Sneaker/Boot boundary, creating a high-leverage concept
for prediction.

Flipping `is_footwear` affects fewer decision boundaries because the
label head already implicitly accounts for footwear membership through
correlated concepts such as `is_legwear_or_footwear` and
`is_footwear_or_bag`. The high flip rates for `is_long_garment` (**0.674**)
and `is_footwear_or_bag` (**0.698**) confirm that these concepts straddle
multiple label boundaries and therefore exert outsized influence on
predictions when intervened upon.

These results demonstrate that CBMs are genuinely steerable — concept
interventions produce meaningful and consistent changes in predictions —
but that the influence of individual concepts depends on how the label
head has organized its decision boundaries, which may not align with
human intuitions about concept importance.

---

## 4. Conclusion

This study confirms that Concept Bottleneck Models introduce a meaningful
accuracy-interpretability tradeoff on Fashion-MNIST. The hybrid
architecture with side-channel dropout largely closes the accuracy gap
while preserving steerability. Concept interventions reveal that model
behavior is sensitive to a subset of high-leverage concepts that do not
always correspond to the most semantically obvious choices. Future work
could explore learned concept sets, non-linear label heads, and extension
to the CelebA dataset for the heavy version of this task.

---

*Figures referenced: see report/figures/ for dropout_sweep_accuracy.png,
concept_performance_bar.png, intervention_ranking.png, and
model_comparison_table.png*
