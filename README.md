# Fashion-MNIST Concept Bottleneck Models

PyTorch implementation of Concept Bottleneck Models (CBMs) on Fashion-MNIST, focused on the tradeoff between classification accuracy, interpretability, and steerability. The project compares a standard CNN baseline, a concept predictor, pure CBMs, and a hybrid CBM with a residual side channel.

The main finding is that a pure concept bottleneck is interpretable but costs about 10 percentage points of accuracy, while the hybrid CBM recovers almost all of the baseline accuracy and still supports meaningful concept interventions.

## Highlights

| Model | Accuracy | AUROC | Notes |
| --- | ---: | ---: | --- |
| Baseline CNN | 93.00% | 0.9958 | Direct image-to-label classifier |
| CBM joint | 82.94% | 0.9895 | End-to-end image-to-concept-to-label model |
| CBM independent | 83.06% | 0.9817 | Frozen concept predictor with trained label head |
| Hybrid CBM, p=0.1 | 92.65% | 0.9950 | Best accuracy/interpretability balance |

The concept predictor reaches a 96.61% macro F1 score across eight deterministic Fashion-MNIST concepts. The weakest concept is `has_collar`, which is visually subtle in 28x28 grayscale images.

## Visual Results

### Model Comparison

![Model comparison table](report/figures/model_comparison_table.png)

The pure CBMs lose accuracy relative to the baseline, but their AUROC remains strong. The hybrid model closes most of the gap while preserving a concept pathway.

### Concept Predictor Performance

![Concept performance bar chart](report/figures/concept_performance_bar.png)

Most concepts are learned with high F1. Fine-grained clothing details, especially collars and outerwear structure, are harder because Fashion-MNIST images are low resolution.

### Hybrid Dropout Sweep

![Hybrid dropout sweep accuracy](report/figures/dropout_sweep_accuracy.png)

The hybrid side-channel dropout sweep shows stable performance from p=0.0 through p=0.7, with the best accuracy at p=0.1. Accuracy degrades only at very high dropout, suggesting the bottleneck carries useful signal even when the side channel is regularized.

### Concept Intervention Ranking

![Concept intervention ranking](report/figures/intervention_ranking.png)

Interventions reveal which concepts most strongly move predictions. `is_closed_footwear`, `is_long_garment`, and `is_outerwear_layer` are the highest-leverage concepts, even though they are not always the most semantically broad concepts.

## Project Structure

```text
cbm_project/
|-- data/                  # Dataset loader code; raw data is downloaded locally
|-- evaluation/            # Metrics and concept intervention analysis
|-- models/                # Baseline, concept predictor, CBM, and hybrid CBM
|-- notebooks/             # Lightweight analysis notebook
|-- report/                # Final report and generated figures
|-- scripts/               # Pipeline and report-generation scripts
|-- training/              # Model training entrypoints
|-- tests/                 # Unit tests for data, models, training, and interventions
|-- config.py              # Shared configuration
`-- requirements.txt
```

## Concepts

The models use eight binary concepts derived from Fashion-MNIST labels:

| Concept | Description |
| --- | --- |
| `is_footwear` | Sandal, sneaker, or ankle boot |
| `is_closed_footwear` | Sneaker or ankle boot |
| `is_footwear_or_bag` | Footwear classes or bag |
| `has_sleeves` | Shirt, pullover, coat, or dress |
| `has_collar` | Shirt, pullover, or coat |
| `is_long_garment` | Trouser, dress, or coat |
| `is_outerwear_layer` | Pullover or coat |
| `is_legwear_or_footwear` | Trouser or footwear classes |

## Setup

Create and activate a Python environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The dataset is downloaded by the training pipeline through torchvision. Raw Fashion-MNIST files and model checkpoints are intentionally ignored by Git.

## Run the Full Pipeline

```bash
bash scripts/run_all.sh
```

The script trains the baseline, concept predictor, CBMs, and hybrid dropout sweep, then generates result figures and report data.

To run individual stages:

```bash
python -m training.train_baseline
python -m training.train_concept_predictor
python -m training.train_cbm --mode joint
python -m training.train_cbm --mode independent
python -m training.run_dropout_sweep
python scripts/generate_report_data.py
```

## Tests

```bash
pytest tests/ -v
```

## Outputs

Generated outputs are written to:

| Path | Contents |
| --- | --- |
| `checkpoints/*.json` | Metrics, dropout sweep results, and intervention summaries |
| `checkpoints/*.pt` | Trained model weights, ignored by Git |
| `report/figures/` | README and report visuals |
| `report/Project1_Report.md` | Full written report |
| `report/Project1_Report_Final.pdf` | PDF version of the final report |

## Key Takeaways

The pure CBM validates the interpretability benefit of forcing decisions through human-readable concepts, but that bottleneck leaves useful visual information behind. The hybrid CBM provides a practical compromise: it recovers nearly baseline-level accuracy while retaining concept predictions and intervention behavior.

The intervention analysis also shows that concept importance is learned by the label head, not simply inherited from human intuition. For example, `is_closed_footwear` is more influential than the broader `is_footwear` concept because it maps more directly to important Fashion-MNIST class boundaries.
