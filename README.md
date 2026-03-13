# ML Benchmark: Anomaly Detection on Scientific Workflow Datasets

A comprehensive benchmark of **6 machine learning models** for anomaly detection across **12 scientific workflow datasets** from [FlowBench (cFlow-Bench)](https://github.com/cshjin/flowbench). This project covers three data modalities — **graph**, **tabular**, and **text** — under both **supervised** and **unsupervised** learning paradigms.

---

## Overview

Scientific workflow executions on distributed infrastructure can exhibit anomalous behavior due to CPU or disk resource constraints. This project benchmarks diverse ML approaches against the FlowBench dataset, which contains **6,352 DAG executions** with systematically injected anomalies across 12 computational science and ML workflows.

### Anomaly Types in the Dataset
| Label | Description |
|-------|-------------|
| `normal` | No anomaly — baseline execution |
| `cpu_2`, `cpu_3`, `cpu_4` | CPU cores restricted on executor nodes |
| `hdd_5`, `hdd_10` | Disk write/read speed capped at 5 or 10 MB/s |

### Workflow Datasets (12 total)
`1000genome`, `casa_nowcast`, `casa_wind_speed`, `eht_difmap`, `eht_imaging`, `eht_smili`, `montage`, `predict_future_sales`, `pycbc_inference`, `pycbc_search`, `somospie`, `variant_calling`

---

## Models Benchmarked

| Model | Modality | Approach | Script |
|-------|----------|----------|--------|
| **Random Forest** | Tabular | Supervised | `scripts/supervised/random_forest_tabular/` |
| **GCN** (Graph Convolutional Network) | Graph | Supervised | `scripts/supervised/gcn_graph/` |
| **RoBERTa** Text Classifier | Text | Supervised | `scripts/supervised/roberta_text/` |
| **GMM** (Gaussian Mixture Model) | Tabular | Unsupervised | `scripts/unsupervised/tabular_gmm/` |
| **GAE** (Graph Autoencoder) | Graph | Unsupervised | `scripts/unsupervised/graph_gae/` |
| **Sentence-BERT + Isolation Forest** | Text | Unsupervised | `scripts/unsupervised/text_sentence_bert/` |

---

## Results Summary

All models evaluated on 12 datasets using **Accuracy**, **F1-score**, and **ROC-AUC**.

### Supervised Models

#### Random Forest (Tabular)
| Dataset | Accuracy | F1-score | ROC-AUC |
|---------|----------|----------|---------|
| 1000genome | 0.807 | 0.696 | 0.880 |
| casa_nowcast | 0.789 | 0.425 | 0.755 |
| casa_wind_speed | 0.811 | 0.401 | 0.767 |
| eht_difmap | 0.797 | 0.408 | 0.728 |
| eht_imaging | 0.859 | 0.517 | 0.845 |
| eht_smili | 0.855 | 0.564 | 0.837 |
| montage | 0.802 | 0.401 | 0.769 |
| predict_future_sales | 0.867 | 0.594 | 0.897 |
| pycbc_inference | 0.880 | 0.578 | 0.894 |
| pycbc_search | 0.817 | 0.374 | 0.762 |
| somospie | 0.844 | 0.529 | 0.851 |
| variant_calling | 0.826 | 0.499 | 0.821 |

#### GCN (Graph Supervised)
| Dataset | Accuracy | F1-score | ROC-AUC |
|---------|----------|----------|---------|
| 1000genome | 0.673 | 0.000 | 0.500 |
| casa_nowcast | 0.782 | 0.046 | 0.621 |
| eht_smili | 0.803 | 0.040 | 0.751 |
| pycbc_inference | 0.834 | 0.311 | 0.852 |
| predict_future_sales | 0.815 | 0.001 | 0.751 |
| *(avg across 12 datasets)* | ~0.793 | ~0.040 | ~0.659 |

**Key finding:** GCN suffers from class imbalance, frequently collapsing F1 to near zero.

#### RoBERTa (Text Supervised)
| Dataset | Accuracy | F1-score | ROC-AUC |
|---------|----------|----------|---------|
| 1000genome | 0.997 | 0.997 | 1.000 |
| eht_imaging | 1.000 | 1.000 | 1.000 |
| eht_smili | 1.000 | 1.000 | 1.000 |
| pycbc_inference | 1.000 | 1.000 | 1.000 |
| somospie | 0.983 | 0.984 | 0.998 |
| variant_calling | 0.901 | 0.912 | 0.705 |
| *(avg across 12 datasets)* | ~0.972 | ~0.970 | ~0.880 |

**Key finding:** RoBERTa is the strongest supervised model, achieving near-perfect scores on most datasets.

---

### Unsupervised Models

#### Graph Autoencoder (GAE)
| Dataset | Accuracy | F1-score | ROC-AUC |
|---------|----------|----------|---------|
| eht_difmap | 0.990 | 0.947 | 1.000 |
| somospie | 0.994 | 0.971 | 1.000 |
| variant_calling | 0.996 | 0.980 | 0.999 |
| casa_nowcast | 0.984 | 0.913 | 0.990 |
| predict_future_sales | 0.982 | 0.911 | 0.996 |
| 1000genome | 0.881 | 0.566 | 0.924 |
| *(avg across 12 datasets)* | ~0.952 | ~0.794 | ~0.969 |

**Key finding:** GAE is the best unsupervised model, competitive with supervised methods.

#### GMM (Tabular Unsupervised)
| Dataset | Accuracy | F1-score | ROC-AUC |
|---------|----------|----------|---------|
| eht_smili | 1.000 | 1.000 | 1.000 |
| eht_difmap | 0.970 | 0.824 | 0.992 |
| montage | 0.972 | 0.828 | 0.982 |
| pycbc_inference | 0.941 | 0.700 | 0.956 |
| casa_nowcast | 0.843 | 0.174 | 0.274 |
| variant_calling | 0.620 | 0.269 | 0.652 |

**Key finding:** GMM excels on EHT and genomics datasets but is inconsistent across others.

#### Sentence-BERT + Isolation Forest (Text Unsupervised)
| Dataset | Accuracy | F1-score | ROC-AUC |
|---------|----------|----------|---------|
| montage | 0.908 | 0.643 | 0.939 |
| 1000genome | 0.915 | 0.386 | 0.624 |
| pycbc_search | 0.919 | 0.418 | 0.766 |
| eht_imaging | 0.250 | 0.069 | 0.287 |
| eht_smili | 0.271 | 0.000 | 0.277 |

**Key finding:** Struggles on many datasets; text-based unsupervised anomaly detection is inherently harder.

---

## Project Structure

```
MLpaper/
├── FlowBench/                        # FlowBench library (submodule/local copy)
│   ├── flowbench/                    # Core dataset loading & benchmark code
│   ├── examples/                     # Demo scripts (PyGOD, PyOD, MLP, GNN, SFT-LoRA)
│   ├── data/                         # Raw dataset archives
│   └── README.md
│
├── data/                             # Processed datasets used by training scripts
│
├── scripts/
│   ├── supervised/
│   │   ├── gcn_graph/                # GCN training scripts
│   │   ├── random_forest_tabular/    # Random Forest training scripts
│   │   └── roberta_text/             # RoBERTa training scripts
│   │       └── train_roberta_text.py
│   ├── unsupervised/
│   │   ├── graph_gae/                # GAE training scripts
│   │   │   └── train_gae_fixed.py
│   │   ├── tabular_gmm/              # GMM training scripts
│   │   │   └── train_gmm_unsupervised.py
│   │   └── text_sentence_bert/       # Sentence-BERT training scripts
│   │       └── train_text_unsupervised_simple.py
│   └── utils/
│       ├── compare_with_paper.py     # Compare results against FlowBench paper
│       ├── compile_text_final_results.py
│       ├── organize_final_project.py
│       └── organize_final_project_improved.py
│
├── results/
│   ├── project_summary.json          # High-level project summary
│   ├── supervised/
│   │   ├── gcn_graph/                # GCN: metrics CSVs, ROC curves, confusion matrices
│   │   ├── random_forest_tabular/    # RF: metrics, feature importance, plots
│   │   └── roberta_text/             # RoBERTa: metrics, ROC curves, confusion matrices
│   └── unsupervised/
│       ├── graph_gae/                # GAE: metrics, heatmaps, confusion matrices
│       ├── tabular_gmm/              # GMM: metrics, heatmaps, ROC curves
│       └── text_sentence_bert/       # SBERT+IF: metrics, ROC curves, confusion matrices
│
├── reports/
│   ├── supervised/
│   │   ├── gcn_graph/gcn_report.md
│   │   ├── random_forest_tabular/random_forest_report.md
│   │   └── roberta_text/roberta_text_report.md
│   └── unsupervised/
│       ├── graph_gae/graph_gae_report.md
│       ├── tabular_gmm/tabular_gmm_report.md
│       └── text_sentence_bert/text_sentence_bert_report.md
│
├── run_all_experiments.py            # Top-level script to run all models
├── train_gcn.py                      # Standalone GCN trainer
├── train_tabular.py                  # Standalone tabular trainer
├── download_datasets.py              # Dataset download helper
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone and Set Up

```bash
git clone https://github.com/IamSamk/ML_Benchmark.git
cd ML_Benchmark
pip install -r requirements.txt
```

For FlowBench library dependencies:
```bash
cd FlowBench
bash setup.sh
cd ..
```

### 2. Download Datasets

```bash
python download_datasets.py
```

Datasets are downloaded into the `data/` folder. Alternatively, use the HuggingFace interface for text data:

```python
from datasets import load_dataset
dataset = load_dataset("cshjin/poseidon", "montage")
```

### 3. Load Data (FlowBench API)

**As graph data (PyTorch Geometric):**
```python
from flowbench.dataset import FlowDataset
dataset = FlowDataset(root="./FlowBench", name="montage")
data = dataset[0]
# data.edge_index  -> graph structure
# data.x           -> node features
# data.y           -> labels
```

**As tabular data (NumPy):**
```python
from flowbench.dataset import FlowDataset
dataset = FlowDataset(root="./FlowBench", name="montage")
data = dataset[0]
X = data.x.numpy()
y = data.y.numpy()
```

**As text data (HuggingFace):**
```python
from datasets import load_dataset
dataset = load_dataset("cshjin/poseidon", "1000genome")
```

### 4. Run Individual Models

```bash
# Supervised
python scripts/supervised/gcn_graph/train_gcn.py
python scripts/supervised/random_forest_tabular/train_random_forest.py
python scripts/supervised/roberta_text/train_roberta_text.py

# Unsupervised
python scripts/unsupervised/graph_gae/train_gae_fixed.py
python scripts/unsupervised/tabular_gmm/train_gmm_unsupervised.py
python scripts/unsupervised/text_sentence_bert/train_text_unsupervised_simple.py
```

### 5. Run All Experiments

```bash
python run_all_experiments.py
```

### 6. Organize Results and Generate Summaries

```bash
python scripts/organize_final_project_improved.py
python scripts/utils/compile_text_final_results.py
```

### 7. Compare Against FlowBench Paper

```bash
python scripts/utils/compare_with_paper.py
```

---

## Dependencies

| Package | Version |
|---------|---------|
| torch | >=1.9.0 |
| transformers | >=4.0.0 |
| sentence-transformers | >=2.0.0 |
| scikit-learn | >=1.0.0 |
| pandas | >=1.3.0 |
| numpy | >=1.21.0 |
| matplotlib | >=3.4.0 |
| seaborn | >=0.11.0 |
| tqdm | >=4.62.0 |

Additional dependencies for graph-based models:
- `torch-geometric` (PyTorch Geometric) for GCN and GAE
- `pygod` for graph-based outlier detection

---

## Model Details

### Random Forest (Supervised, Tabular)
- Uses node-level tabular features extracted from workflow execution traces
- Handles class imbalance via `class_weight='balanced'`
- Outputs probability scores for ROC-AUC computation
- Strong generalist: average ROC-AUC ~0.82 across all 12 datasets

### GCN — Graph Convolutional Network (Supervised, Graph)
- Encodes workflow DAGs as graphs; nodes = workflow tasks, edges = dependencies
- 2-layer GCN with early stopping
- Struggles with class imbalance — F1 often near zero
- Best on `pycbc_inference` (ROC-AUC 0.852, F1 0.311)

### RoBERTa (Supervised, Text)
- Fine-tuned `roberta-base` on serialized workflow execution logs
- Best overall model — achieves perfect scores on 4 of 12 datasets
- Average accuracy ~97%, average F1 ~97%
- Some datasets (e.g., `variant_calling`) remain challenging for text-based approaches

### GAE — Graph Autoencoder (Unsupervised, Graph)
- Learns a compressed graph representation; high reconstruction error → anomaly
- Best unsupervised model — average ROC-AUC ~0.969
- Competitive with or outperforms supervised models on several datasets
- Strong on `somospie`, `variant_calling`, `eht_difmap` (ROC-AUC ≥ 0.999)

### GMM — Gaussian Mixture Model (Unsupervised, Tabular)
- Fits a GMM to tabular features; low log-likelihood → anomaly
- Very strong on EHT and genomics datasets (`eht_smili`: perfect scores)
- Inconsistent: breaks down on `casa_nowcast` and `variant_calling`

### Sentence-BERT + Isolation Forest (Unsupervised, Text)
- Embeds workflow text with `all-MiniLM-L6-v2`; scores anomalies with Isolation Forest
- Most variable model: excellent on `montage` (ROC-AUC 0.939), poor on EHT datasets
- Baseline for unsupervised text anomaly detection

---

## Key Findings

1. **RoBERTa dominates** supervised learning — fine-tuned LLMs capture workflow semantics far better than structured/graph models when text logs are available.

2. **GAE is a strong unsupervised baseline** — without any labels, it achieves near-supervised performance by leveraging graph structure.

3. **GCN alone is insufficient** for imbalanced anomaly detection — graph structure without careful imbalance handling leads to degenerate classifiers.

4. **Modality matters** — text-based models excel when logs are rich, graph-based models shine when structure is informative, tabular GMMs work well on lower-dimensional, well-separated feature spaces.

5. **Class imbalance is the primary challenge** — most datasets have >80% normal samples; F1-score is a more informative metric than accuracy alone.

---

## Reports

Detailed per-model analysis is in the `reports/` directory:

| Report | Path |
|--------|------|
| GCN | `reports/supervised/gcn_graph/gcn_report.md` |
| Random Forest | `reports/supervised/random_forest_tabular/random_forest_report.md` |
| RoBERTa | `reports/supervised/roberta_text/roberta_text_report.md` |
| GAE | `reports/unsupervised/graph_gae/graph_gae_report.md` |
| GMM | `reports/unsupervised/tabular_gmm/tabular_gmm_report.md` |
| Sentence-BERT | `reports/unsupervised/text_sentence_bert/text_sentence_bert_report.md` |

---

## Dataset Reference

This project uses the **FlowBench (cFlow-Bench)** dataset:

> *cFlow-Bench: A Dataset and Benchmarks for Computational Workflow Anomaly Detection*
> Paper: [arXiv:2306.09930](https://arxiv.org/abs/2306.09930)
> HuggingFace: `cshjin/poseidon`

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

---

## License

Code in this repository is released under the [MIT License](LICENSE).
