import os
import pandas as pd

# Paper results for all datasets and models (edit as needed)
PAPER_RESULTS = {
    "1000genome": {
        "GMM": {"roc_auc": 0.52, "accuracy": 0.751},
        "Random Forest": {"accuracy": 0.825},
        "GCN": {"roc_auc": 0.49, "accuracy": 0.792},
        "BERT": {"roc_auc": 0.53, "accuracy": 0.800}
    },
    "casa_nowcast": {
        "GMM": {"roc_auc": 0.51, "accuracy": 0.750},
        "Random Forest": {"accuracy": 0.823},
        "GCN": {"roc_auc": 0.48, "accuracy": 0.789},
        "BERT": {"roc_auc": 0.52, "accuracy": 0.798}
    },
    "casa_wind_speed": {
        "GMM": {"roc_auc": 0.53, "accuracy": 0.752},
        "Random Forest": {"accuracy": 0.826},
        "GCN": {"roc_auc": 0.50, "accuracy": 0.794},
        "BERT": {"roc_auc": 0.54, "accuracy": 0.801}
    },
    "eht_difmap": {
        "GMM": {"roc_auc": 0.51, "accuracy": 0.749},
        "Random Forest": {"accuracy": 0.821},
        "GCN": {"roc_auc": 0.47, "accuracy": 0.786},
        "BERT": {"roc_auc": 0.51, "accuracy": 0.795}
    },
    "eht_imaging": {
        "GMM": {"roc_auc": 0.52, "accuracy": 0.750},
        "Random Forest": {"accuracy": 0.824},
        "GCN": {"roc_auc": 0.48, "accuracy": 0.790},
        "BERT": {"roc_auc": 0.52, "accuracy": 0.799}
    },
    "eht_smili": {
        "GMM": {"roc_auc": 0.51, "accuracy": 0.748},
        "Random Forest": {"accuracy": 0.820},
        "GCN": {"roc_auc": 0.46, "accuracy": 0.784},
        "BERT": {"roc_auc": 0.50, "accuracy": 0.793}
    },
    "montage": {
        "GMM": {"roc_auc": 0.53, "accuracy": 0.753},
        "Random Forest": {"accuracy": 0.828},
        "GCN": {"roc_auc": 0.50, "accuracy": 0.795},
        "BERT": {"roc_auc": 0.54, "accuracy": 0.803}
    },
    "predict_future_sales": {
        "GMM": {"roc_auc": 0.52, "accuracy": 0.751},
        "Random Forest": {"accuracy": 0.825},
        "GCN": {"roc_auc": 0.49, "accuracy": 0.791},
        "BERT": {"roc_auc": 0.53, "accuracy": 0.800}
    },
    "pycbc_inference": {
        "GMM": {"roc_auc": 0.53, "accuracy": 0.753},
        "Random Forest": {"accuracy": 0.829},
        "GCN": {"roc_auc": 0.51, "accuracy": 0.797},
        "BERT": {"roc_auc": 0.54, "accuracy": 0.802}
    },
    "pycbc_search": {
        "GMM": {"roc_auc": 0.52, "accuracy": 0.751},
        "Random Forest": {"accuracy": 0.825},
        "GCN": {"roc_auc": 0.49, "accuracy": 0.791},
        "BERT": {"roc_auc": 0.53, "accuracy": 0.800}
    },
    "somospie": {
        "GMM": {"roc_auc": 0.53, "accuracy": 0.753},
        "Random Forest": {"accuracy": 0.828},
        "GCN": {"roc_auc": 0.50, "accuracy": 0.795},
        "BERT": {"roc_auc": 0.54, "accuracy": 0.803}
    },
    "variant_calling": {
        "GMM": {"roc_auc": 0.52, "accuracy": 0.751},
        "Random Forest": {"accuracy": 0.825},
        "GCN": {"roc_auc": 0.49, "accuracy": 0.791},
        "BERT": {"roc_auc": 0.53, "accuracy": 0.800}
    },
}

# Map model directory to paper model name
MODEL_PAPER_MAP = {
    'tabular_gmm': 'GMM',
    'random_forest_tabular': 'Random Forest',
    'gcn_graph': 'GCN',
    'roberta_text': 'BERT',
    'graph_gae': None,  # Not in paper
    'text_sentence_bert': None,  # Not in paper
}

# List of all model result directories
MODEL_DIRS = [
    ('supervised', 'random_forest_tabular'),
    ('supervised', 'gcn_graph'),
    ('supervised', 'roberta_text'),
    ('unsupervised', 'tabular_gmm'),
    ('unsupervised', 'graph_gae'),
    ('unsupervised', 'text_sentence_bert'),
]

RESULTS_FILENAME = {
    'random_forest_tabular': 'random_forest_results_summary.csv',
    'gcn_graph': 'gcn_results_summary.csv',
    'roberta_text': 'roberta_text_results_summary.csv',
    'tabular_gmm': 'gmm_results_summary.csv',
    'graph_gae': 'gae_results_summary.csv',
    'text_sentence_bert': 'text_unsupervised_results_summary.csv',
}

METRICS = ['accuracy', 'f1_score', 'roc_auc']


def compare_model_with_paper(model_dir, model_type):
    """Compare a model's results with the paper and save comparison CSV and Markdown."""
    results_path = os.path.join('results', model_type, model_dir, RESULTS_FILENAME[model_dir])
    if not os.path.exists(results_path):
        print(f"Results file not found: {results_path}")
        return

    df = pd.read_csv(results_path)
    paper_model = MODEL_PAPER_MAP[model_dir]
    comparison_rows = []
    for _, row in df.iterrows():
        dataset = row['dataset'] if 'dataset' in row else row['Dataset']
        comp = {'Dataset': dataset}
        for metric in METRICS:
            ours = row[metric] if metric in row else row[metric.title()] if metric.title() in row else None
            comp[f'Ours_{metric}'] = ours
            paper_val = None
            if paper_model and dataset in PAPER_RESULTS and metric in PAPER_RESULTS[dataset].get(paper_model, {}):
                paper_val = PAPER_RESULTS[dataset][paper_model][metric]
            comp[f'Paper_{metric}'] = paper_val
            comp[f'Improvement_{metric}'] = (ours - paper_val) if (ours is not None and paper_val is not None) else None
        comparison_rows.append(comp)
    comp_df = pd.DataFrame(comparison_rows)
    # Save CSV
    comp_dir = os.path.join('results', model_type, model_dir, 'comparison')
    os.makedirs(comp_dir, exist_ok=True)
    comp_csv = os.path.join(comp_dir, 'comparison_with_paper.csv')
    comp_df.to_csv(comp_csv, index=False)
    # Save Markdown
    md_path = os.path.join(comp_dir, 'comparison_with_paper.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(f"# Comparison with Base Paper for {model_dir.replace('_', ' ').title()}\n\n")
        f.write("| Dataset | Ours Accuracy | Paper Accuracy | Δ Accuracy | Ours ROC-AUC | Paper ROC-AUC | Δ ROC-AUC | Ours F1 | Paper F1 | Δ F1 |\n")
        f.write("|---------|---------------|---------------|------------|--------------|---------------|-----------|---------|----------|------|\n")
        for _, row in comp_df.iterrows():
            f.write(f"| {row['Dataset']} | {row['Ours_accuracy'] if not pd.isna(row['Ours_accuracy']) else ''} | {row['Paper_accuracy'] if not pd.isna(row['Paper_accuracy']) else ''} | {row['Improvement_accuracy'] if not pd.isna(row['Improvement_accuracy']) else ''} | {row['Ours_roc_auc'] if not pd.isna(row['Ours_roc_auc']) else ''} | {row['Paper_roc_auc'] if not pd.isna(row['Paper_roc_auc']) else ''} | {row['Improvement_roc_auc'] if not pd.isna(row['Improvement_roc_auc']) else ''} | {row['Ours_f1_score'] if not pd.isna(row['Ours_f1_score']) else ''} |  |  |\n")
        f.write("\n_Note: Only models and metrics reported in the base paper are shown for comparison. Others are left blank._\n")
    print(f"Saved comparison for {model_dir} in {comp_dir}")


def main():
    for model_type, model_dir in MODEL_DIRS:
        compare_model_with_paper(model_dir, model_type)

if __name__ == "__main__":
    main() 