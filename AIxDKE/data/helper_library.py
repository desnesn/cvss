#############
# LIBRARIES #
#############

import matplotlib.pyplot as plt
import numpy as np
import nvdlib
import seaborn as sns
import pandas as pd
import re
import torch

from cvss import CVSS2, CVSS3, CVSS4
from collections import Counter

###############
# SHARED DATA #
###############

# CVSSV31 METRICS #
baseSeverity = ["NONE", "LOW","MEDIUM","HIGH","CRITICAL"]
attackVector = ["ADJACENT_NETWORK", "LOCAL", "NETWORK", "PHYSICAL"]
attackComplexity = ["LOW", "HIGH"]
privilegesRequired = ["NONE", "LOW", "HIGH"]
userInteraction = ["NONE", "REQUIRED"]
scope = ["UNCHANGED", "CHANGED"]
confidentialityImpact = ["NONE","LOW","HIGH"]
integrityImpact = ["NONE","LOW","HIGH"]
availabilityImpact = ["NONE","LOW","HIGH"]

# number_of_severities = len(baseSeverity)
# base_metrics_dim = 8 #len([AV, AC, PR, UI, S, C, I, A])
cve_output_sizes = [len(baseSeverity), len(attackVector), len(attackComplexity),
                    len(privilegesRequired), len(userInteraction), len(scope),
                    len(confidentialityImpact), len(integrityImpact), len(availabilityImpact)]

####################
# HELPER FUNCTIONS #
####################

# Print a dictionary nicely
# def print_dict(d, name):
#     print(f"{name} =")
#     print("{")
#     for key, value in d.items():
#         print(f"'{key}': {value}")
#     print("}")


# Extracts a specific sub-item from a list of dictionaries into a vector
# def extract_subitem_vector(list_of_dicts, key):
#     return [d[key] for d in list_of_dicts]


# Converts strings in a vector to numbers based on their position in a list of strings
def map_strings_to_numbers(string_vector, string_list):
  
    string_to_number = {s: i for i, s in enumerate(string_list)}
    return [string_to_number[s] for s in string_vector]

# Convert a report sring to a dataframe
def convert_report_text_to_dataframe(report):
    # 1. Break the entire single-line string into flat tokens
    tokens = report.split()
    
    # 2. Skip the first 4 tokens ('precision', 'recall', 'f1-score', 'support')
    data_tokens = tokens[4:]
    
    rows = []
    i = 0
    
    # 3. Parse sequentially based on the class label structures
    while i < len(data_tokens):
        label = data_tokens[i]
    
        if label in ["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]:
            # Standard rows have 4 numeric metrics following the label
            rows.append([
                label,
                float(data_tokens[i + 1]),
                float(data_tokens[i + 2]),
                float(data_tokens[i + 3]),
                int(data_tokens[i + 4]),
            ])
            i += 5
    
        elif label == "accuracy":
            # Accuracy only has an f1-score (overall accuracy) and a support total
            rows.append([label, None, None, float(data_tokens[i + 1]), int(data_tokens[i + 2])])
            i += 3
    
        elif label in ["macro", "weighted"]:
            # Averages span two text labels ('macro', 'avg') followed by 4 metrics
            full_label = f"{label} avg"
            rows.append([
                full_label,
                float(data_tokens[i + 2]),
                float(data_tokens[i + 3]),
                float(data_tokens[i + 4]),
                int(data_tokens[i + 5]),
            ])
            i += 6
        else:
            i += 1  # Safety increment
    
    # 4. Construct the clean DataFrame
    df = pd.DataFrame(
        rows, columns=["class", "precision", "recall", "f1-score", "support"]
    ).set_index("class")

    return df


def format_classification_report(report_dict: dict, digits: int = 2) -> str:
    """
    Converts a classification report dictionary into a formatted string.
    
    :param report_dict: Dictionary containing precision, recall, f1-score, and support.
    :param digits: Number of decimal places to format float metrics (default: 2).
    :return: Formatted text report string.
    """
    special_keys = {'accuracy', 'macro avg', 'weighted avg'}
    class_labels = [k for k in report_dict.keys() if k not in special_keys]
    
    # Determine maximum width for class names (minimum 12)
    width = max([len(str(k)) for k in report_dict.keys()] + [12])
    
    # Standard column widths
    p_width, r_width, f1_width, sup_width = 11, 10, 10, 10
    
    lines = []
    
    # Header
    header = (
        f"{'':>{width}}"
        f"{'precision':>{p_width}}"
        f"{'recall':>{r_width}}"
        f"{'f1-score':>{f1_width}}"
        f"{'support':>{sup_width}}"
    )
    lines.append(header)
    lines.append("")
    
    # Per-class rows
    for label in class_labels:
        metrics = report_dict[label]
        p = f"{metrics['precision']:.{digits}f}"
        r = f"{metrics['recall']:.{digits}f}"
        f1 = f"{metrics['f1-score']:.{digits}f}"
        sup = int(round(metrics['support']))
        
        lines.append(
            f"{label:>{width}}"
            f"{p:>{p_width}}"
            f"{r:>{r_width}}"
            f"{f1:>{f1_width}}"
            f"{sup:>{sup_width}}"
        )
        
    lines.append("")
    
    # Accuracy row
    if 'accuracy' in report_dict:
        acc_val = report_dict['accuracy']
        
        # Calculate total support from averages or sum of classes
        if 'weighted avg' in report_dict:
            total_sup = int(round(report_dict['weighted avg']['support']))
        else:
            total_sup = sum(int(round(report_dict[lbl]['support'])) for lbl in class_labels)
            
        acc_str = f"{acc_val:.{digits}f}"
        empty_cols = " " * (p_width + r_width)
        
        lines.append(
            f"{'accuracy':>{width}}"
            f"{empty_cols}"
            f"{acc_str:>{f1_width}}"
            f"{total_sup:>{sup_width}}"
        )
        
    # Macro and Weighted averages
    for avg_key in ['macro avg', 'weighted avg']:
        if avg_key in report_dict:
            metrics = report_dict[avg_key]
            p = f"{metrics['precision']:.{digits}f}"
            r = f"{metrics['recall']:.{digits}f}"
            f1 = f"{metrics['f1-score']:.{digits}f}"
            sup = int(round(metrics['support']))
            
            lines.append(
                f"{avg_key:>{width}}"
                f"{p:>{p_width}}"
                f"{r:>{r_width}}"
                f"{f1:>{f1_width}}"
                f"{sup:>{sup_width}}"
            )
            
    return "\n".join(lines)


########
# CVSS #
########

# 1. Add a text cleaning function for CVE domains
def clean_cve_text(text: str) -> str:
    """Removes noise commonly found in CVE descriptions."""
    if not isinstance(text, str):
        return ""

    # Replace URLs with a special token
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', ' HTTPURL ', text)

    # Replace CVE IDs (e.g., CVE-2023-12345) with a generic token
    text = re.sub(r'CVE-\d{4}-\d{4,}', ' CVEID ', text)

    # Replace hex memory addresses (e.g., 0x4f3) with a generic token
    text = re.sub(r'0x[a-fA-F0-9]+', ' HEXADDR ', text)

    # Replace standalone commit hashes (7-40 hex chars) with a generic token
    text = re.sub(r'\b[a-fA-F0-9]{7,40}\b', ' COMMITHASH ', text)

    # Replace kernel version strings (e.g., v5.10.0, 6.1-rc1, 5.10.x)
    text = re.sub(r'\bv?\d+\.\d+(?:\.\d+)?(?:-rc\d+)?(?:\.x)?\b', ' KERNELVER ', text)

    # Replace kernel config options (e.g., CONFIG_MEMCG)
    text = re.sub(r'\bCONFIG_[A-Z_]+\b', ' KERNELCONFIG ', text)

    # Replace long file paths with a generic token
    text = re.sub(r'(/[a-zA-Z0-9_.-]+)+', ' FILEPATH ', text)

    # Replace stack trace markers
    text = re.sub(r'\b(Call Trace|RIP|RSP|BUG|WARNING|Oops):', ' STACKTRACE ', text)

    # Remove extra whitespaces caused by the replacements
    text = re.sub(r'\s+', ' ', text).strip()

    # Since you are using bert-base-uncased, we lowercase it (tokenizer does this too, but good practice)
    return text.lower()

def get_severity_by_score(score):
    if (score == 0.0):# or (score < 0.0 or score > 10.0):
        return "NONE"
    elif (score > 0.0) and (score < 4.0):
        return "LOW"
    elif (score >= 4.0) and (score < 7.0):
        return "MEDIUM"
    elif (score >= 7.0) and (score < 9.0):
        return "HIGH"
    elif (score >= 9.0) and (score <= 10.0):
        return "CRITICAL"
    else:
        return "ERROR"

def sev_class_distribution(train_metrics, valid_metrics, total_metrics):

    train_sevs = [metric.baseSeverity for metric in train_metrics]
    valid_sevs = [metric.baseSeverity for metric in valid_metrics]
    total_sevs = [metric.baseSeverity for metric in total_metrics]
    
    train_sev_counts = Counter(train_sevs)
    valid_sev_counts = Counter(valid_sevs)
    total_sev_counts = Counter(total_sevs)
    
    total_train_samples = len(train_sevs)
    total_valid_samples = len(valid_sevs)
    total_samples       = len(total_sevs)
    
    train_percentage = total_train_samples / total_samples * 100
    valid_percentage = total_valid_samples / total_samples * 100
    
    print(f"SEVERITY CLASS DISTRIBUTION")
    print('-'*96)
    header = [f"{'Severity':<15}", f"{'Count':<10}", f"{' Percentage':<10}", f"{'Count':<10}", f"{' Percentage':<10}", f"{'Count':<10}", f"{'Percentage':<10}"]
    # top_header = [f"{'':<15}", f"{'TRAINING DATASET':<25}", f"{'VALIDATION DATASET':<25}", f"{'TOTAL DATASET':<10}"]
    # print(" | ".join(top_header))
    print(' '*16 + f"| TRAIN DATA {train_percentage:>12.2f}% | VALID DATA {valid_percentage:>12.2f}% | TOTAL DATA  {train_percentage+valid_percentage:>10.2f}%")
    print(" | ".join(header))
    print('-'*96)
    
    # Iterate through the defined baseSeverity list to ensure consistent order and include all classes
    for severity_label in baseSeverity:
      #if severity_label == "NONE":
      #    continue
      train_count = train_sev_counts.get(severity_label, 0)
      valid_count = valid_sev_counts.get(severity_label, 0)
      total_count = total_sev_counts.get(severity_label, 0)
    
      train_percentage = (train_count / total_samples) * 100 if total_samples > 0 else 0.0
      valid_percentage = (valid_count / total_samples) * 100 if total_samples > 0 else 0.0
      total_percentage = (total_count / total_samples) * 100 if total_samples > 0 else 0.0
    
      print(f"{severity_label:<15} | {train_count:<10} | {train_percentage:>10.2f}% | {valid_count:<10} | {valid_percentage:>10.2f}% | {total_count:<10} | {total_percentage:>9.2f}%")
    
    # print("-" * (15 + 10 + 12 + 5))
    print('-'*96)
    print(f"TOTAL" + ' '*11 + f"| {total_train_samples:<11}|" + ' '*13 + f"| {total_valid_samples:<11}|" + ' '*13 + f"| {total_samples:<11}")
    print('-'*96)


def dataset_distribution(metrics):

    total_sevs = [metric.baseSeverity for metric in metrics]
    total_sev_counts = Counter(total_sevs)
    total_samples = len(total_sevs)
    
    train_percentage = 100
    
    print(f"CLASS DISTRIBUTION")
    print('-'*43)
    header = [f"{'Severity':<15}", f"{'Count':<10}", f"{' Percentage':<10}"]
    
    print(' '*16 + f"| TOTAL DATA  {train_percentage:>10.2f}%")
    print(" | ".join(header))
    print('-'*43)

    # Iterate through the defined baseSeverity list to ensure consistent order and include all classes
    for severity_label in baseSeverity:
      total_count = total_sev_counts.get(severity_label, 0)
      total_percentage = (total_count / total_samples) * 100 if total_samples > 0 else 0.0
      print(f"{severity_label:<15} | {total_count:<10} | {total_percentage:>9.2f}%")

    print('-'*43)
    print(f"TOTAL" + ' '*11 + f"| {total_samples:<11}|" + f" {train_percentage:>9.2f}%")
    print('-'*43)


def print_cvssv31(metric, string):

    cvss_mappings = {
    'AV': attackVector, 'AC': attackComplexity, 'PR': privilegesRequired,
    'UI': userInteraction, 'S': scope, 'C': confidentialityImpact,
    'I': integrityImpact, 'A': availabilityImpact
    }
    
    print(f"{string}")
    print("{")

    if(isinstance(metric, CVSS3)):

        cvss = []
        for key, lst in cvss_mappings.items():
            metric_val = metric.metrics.get(key)
            if metric_val:
                # Find the first item in the list that starts with the metric_val letter
                # next() is highly efficient here as it stops searching the moment it finds a match
                match = next((item for item in lst if item.startswith(metric_val)), None)
                if match:
                    cvss.append(match)
                    
        print(f"\tAttack Vector:       '{cvss[0]}'")
        print(f"\tAttack Complexity:   '{cvss[1]}'")
        print(f"\tPrivileges Required: '{cvss[2]}'")
        print(f"\tUser Interaction:    '{cvss[3]}'")
        print(f"\tScope:               '{cvss[4]}'")
        print(f"\tConfidentiality:     '{cvss[5]}'")
        print(f"\tIntegrity:           '{cvss[6]}'")
        print(f"\tAvailability:        '{cvss[7]}'")
    elif(isinstance(metric, nvdlib.classes.CVE)):
        print(f"\tattackVector:          '{metric.attackVector}'")
        print(f"\tattackComplexity:      '{metric.attackComplexity}'")
        print(f"\tprivilegesRequired:    '{metric.privilegesRequired}'")
        print(f"\tuserInteraction:       '{metric.userInteraction}'")
        print(f"\tscope:                 '{metric.scope}'")
        print(f"\tconfidentialityImpact: '{metric.confidentialityImpact}'")
        print(f"\tintegrityImpact:       '{metric.integrityImpact}'")
        print(f"\tavailabilityImpact:    '{metric.availabilityImpact}'")
    print("}")
    
############################
# PER-METRIC LATEX OUTPUT  #
############################

metric_names = ['AV', 'AC', 'PR', 'UI', 'S', 'C', 'I', 'A']
metric_label_maps = {
    'AV': attackVector,
    'AC': attackComplexity,
    'PR': privilegesRequired,
    'UI': userInteraction,
    'S':  scope,
    'C':  confidentialityImpact,
    'I':  integrityImpact,
    'A':  availabilityImpact,
}


def format_per_metric_latex_table(metric_reports, digits=4, multiplier=1):
    """
    Formats per-metric classification results as a LaTeX table row set.

    Args:
        metric_reports: dict keyed by metric name ('AV', 'AC', ...) where each
                        value is a classification_report output_dict.
        digits: decimal places for metrics.

    Returns:
        String with LaTeX-formatted rows separated by '&'.
    """
    lines = []
    lines.append(f"% Per-metric results (Accuracy & Macro Precision & Macro Recall & Macro F1-Score)")
    lines.append(r"Metric & Accuracy & Precision & Recall & F1-Score \\")
    lines.append(r"\hline")

    for name in metric_names:
        report = metric_reports.get(name)
        if report is None:
            continue
        acc = report.get('accuracy', 0.0) * multiplier
        macro = report.get('macro avg', {})
        p = macro.get('precision', 0.0) * multiplier
        r = macro.get('recall', 0.0) * multiplier
        f1 = macro.get('f1-score', 0.0) * multiplier
        lines.append(f"{name} & {acc:.{digits}f} & {p:.{digits}f} & {r:.{digits}f} & {f1:.{digits}f} \\\\")

    return "\n".join(lines)


def format_severity_latex_table(report, digits=4):
    """
    Formats severity classification results as LaTeX table rows.

    Args:
        report: classification_report output_dict (without NONE).
        digits: decimal places.

    Returns:
        String with LaTeX-formatted rows separated by '&'.
    """
    lines = []
    lines.append(f"% Severity results (Precision & Recall & F1-Score & Support)")
    lines.append(r"Severity & Precision & Recall & F1-Score & Support \\")
    lines.append(r"\hline")

    for label in ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']:
        if label not in report:
            continue
        m = report[label]
        lines.append(f"{label} & {m['precision']:.{digits}f} & {m['recall']:.{digits}f} & {m['f1-score']:.{digits}f} & {int(m['support'])} \\\\")

    lines.append(r"\hline")
    if 'accuracy' in report:
        acc = report['accuracy']
        total = int(report.get('weighted avg', {}).get('support', 0))
        lines.append(f"Accuracy & & & {acc:.{digits}f} & {total} \\\\")
    for avg_key in ['macro avg', 'weighted avg']:
        if avg_key in report:
            m = report[avg_key]
            lines.append(f"{avg_key} & {m['precision']:.{digits}f} & {m['recall']:.{digits}f} & {m['f1-score']:.{digits}f} & {int(m['support'])} \\\\")

    return "\n".join(lines)


#############
# PLOT DATA #
#############

# Print training data displaying avg_loss, avg_text_loss, avg_base_loss accordingly with epochs
def plot_loss_curves(loss, text_loss, base_loss, graph_label, position, epochs=None):
    """
    Displays overall loss along with component losses (severity and base metrics) over epochs.

    Args:
        loss (list): Total loss values per epoch.
        text_loss (list): Severity/text loss values per epoch.
        base_loss (list): Base metrics loss values per epoch.
        graph_label (str): Prefix label for legend and chart title.
        epochs (int, optional): Total epochs. Inferred automatically if None.
    """
    # Infer total epochs from data length to prevent array shape mismatches
    num_epochs = len(loss) if epochs is None else epochs
    epochs_range = range(1, num_epochs + 1)

    plt.figure(figsize=(10, 6))

    # Plot total loss and loss components with distinct markers
    plt.plot(epochs_range, loss, marker='o', linewidth=2, label=f"{graph_label} Total Loss")
    plt.plot(epochs_range, text_loss, marker='s', linewidth=2, label=f"{graph_label} Severity Loss")
    plt.plot(epochs_range, base_loss, marker='^', linewidth=2, label=f"{graph_label} Base Metrics Loss")

    plt.title(f"{graph_label} Loss over Epochs", fontsize=14, pad=12)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)

    # Force x-axis ticks to display as discrete integer epoch numbers
    plt.xticks(epochs_range)

    plt.legend(loc=position, fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()

def plot_accuracy_curve(valid_accuracies, position, graph_label="Validation", epochs=None):
    """
    Displays the accuracy curve over training epochs.

    Args:
        valid_accuracies (list): List of validation accuracy scores per epoch.
        graph_label (str): Label prefix for graph title and legend.
        epochs (int, optional): Total epochs. Defaults to len(valid_accuracies).
    """
    # Automatically infer epoch count from data length to prevent dimension mismatches
    num_epochs = len(valid_accuracies) if epochs is None else epochs
    epochs_range = range(1, num_epochs + 1)

    plt.figure(figsize=(10, 6))

    # Add markers to clearly indicate discrete evaluation steps
    plt.plot(
        epochs_range, 
        valid_accuracies, 
        marker='o', 
        linestyle='-', 
        linewidth=2, 
        label=f"{graph_label} Accuracy"
    )

    plt.title(f"{graph_label} Accuracy over Epochs", fontsize=14, pad=12)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)

    # Force x-axis ticks to display as discrete integer epoch numbers
    plt.xticks(epochs_range)

    plt.legend(loc=position)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()

##############
# DATA PLOTS #
##############

# Convert and use report with dataframe
# Bar charts displaying precision, recall, f1-score accordingly
def plot_classification_report_bar_charts(report, labels, metric_name, position, skip_zero_support=True):
    """
    Displays a grouped bar chart for precision, recall, and f1-score
    from a classification_report output_dict.
    """
    precision_scores = [report[label]['precision'] for label in labels]
    recall_scores = [report[label]['recall'] for label in labels]
    f1_scores = [report[label]['f1-score'] for label in labels]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width, precision_scores, width, label='Precision', color='#1f77b4')
    rects2 = ax.bar(x, recall_scores, width, label='Recall', color='#ff7f0e')
    rects3 = ax.bar(x + width, f1_scores, width, label='F1-score', color='#2ca02c')

    ax.set_ylabel('Score')
    ax.set_title(f"Classification report for {metric_name} metrics")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)  # Extended upper bound so top labels don't get cut off
    ax.legend(loc=position)
    ax.grid(axis='y', linestyle='--', alpha=0.6)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    fig.tight_layout()
    plt.show()


def plot_confusion_matrix_heatmap(
    confusion_matrix_data: np.ndarray,
    class_labels: list[str],
    title: str = "CVSS Base Severity heatmap",
    cmap: str = "Blues",
    figsize: tuple = (8, 6),
    reverse_order: bool = True
) -> None:
    """
    Plots a confusion matrix as a heatmap with row-normalized recall values.
    """
    cm = np.asarray(confusion_matrix_data)
    
    # Input validation
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("confusion_matrix_data must be a square 2D NumPy array.")

    if len(class_labels) != cm.shape[0]:
        raise ValueError("Length of class_labels must match matrix dimensions.")

    # Vectorized row-wise normalization (handling zero division safely)
    row_sums = cm.sum(axis=1, keepdims=True)
    normalized_matrix = np.divide(
        cm, row_sums, 
        out=np.zeros_like(cm, dtype=float), 
        where=row_sums != 0
    )

    # Vectorized text annotations: Count\n(Accuracy)
    annot_labels = np.array([
        [f"{cnt}\n({acc:.2f})" for cnt, acc in zip(row_cnt, row_acc)]
        for row_cnt, row_acc in zip(cm, normalized_matrix)
    ])

    # Reversing axis order if high severity (e.g., CRITICAL) is preferred at top-left
    if reverse_order:
        plot_matrix = normalized_matrix[::-1, ::-1]
        plot_annot = annot_labels[::-1, ::-1]
        labels = class_labels[::-1]
    else:
        plot_matrix = normalized_matrix
        plot_annot = annot_labels
        labels = class_labels

    # Plot figure
    plt.figure(figsize=figsize)
    sns.heatmap(
        plot_matrix,
        annot=plot_annot,
        fmt="",
        cmap=cmap,
        cbar=True,
        vmin=0,
        vmax=1,
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(title, fontsize=14, pad=12)
    plt.xlabel("Predicted Label", fontsize=11)
    plt.ylabel("True Label", fontsize=11)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()

#################
# CLASS WEIGHTS #
#################

# def compute_metric_class_weights(
#     train_dataset,
#     valid_dataset=None,
#     method: str = "ISNS",
#     beta: float = 0.999,
#     device: str | torch.device = "cpu",
# ) -> list[torch.Tensor]:
#     """
#     Computes PyTorch tensor class weights for multi-task CVSS metric classification.

#     Parameters
#     ----------
#     train_dataset : object
#         Training dataset containing target attributes.
#     valid_dataset : object, optional
#         Validation dataset to combine with train_dataset for counting.
#     method : str or None
#         Weighting strategy:
#         - None / 'none': Uniform weights (1.0 for all classes)
#         - 'INS': Inverse of Number of Samples (1 / N)
#         - 'SNS': Square Root of Number of Samples (sqrt(N))
#         - 'ISNS': Inverse Square Root of Number of Samples (1 / sqrt(N))
#         - 'ENS': Effective Number of Samples (Class-Balanced Loss, Cui et al.)
#     beta : float, default=0.999
#         Hyperparameter for ENS controlling effective sample saturation (typically 0.9 to 0.9999).
#     device : str or torch.device
#         PyTorch target device for returning tensors.

#     Returns
#     -------
#     list[torch.Tensor]
#         List of 1D PyTorch float tensors containing class weights for each metric.
#     """
#     # Define mapping of metric class counts (lengths) to target dataset attribute names
#     metrics_spec = [
#         (len(attackVector), "attackVectors"),
#         (len(attackComplexity), "attackComplexities"),
#         (len(privilegesRequired), "privilegesRequireds"),
#         (len(userInteraction), "userInteractions"),
#         (len(scope), "scopes"),
#         (len(confidentialityImpact), "confidentialityImpacts"),
#         (len(integrityImpact), "integrityImpacts"),
#         (len(availabilityImpact), "availabilityImpacts"),
#     ]

#     method_str = str(method).upper() if method is not None else "NONE"
#     metrics_weights = []

#     for num_classes, attr_name in metrics_spec:
#         # Extract targets
#         targets = getattr(train_dataset, attr_name)
#         if valid_dataset is not None:
#             targets = targets + getattr(valid_dataset, attr_name)
#         targets_arr = np.array(targets)

#         # 1. No weighting (Uniform)
#         if method_str in ("NONE", "UNIFORM"):
#             weights = np.ones(num_classes, dtype=np.float32)

#         else:
#             # Count frequency of each class in target labels
#             counts = np.bincount(targets_arr, minlength=num_classes).astype(
#                 np.float32
#             )
#             # Avoid division by zero for unobserved classes
#             counts = np.maximum(counts, 1.0)

#             # 2. Inverse of Number of Samples (INS)
#             if method_str == "INS":
#                 weights = 1.0 / counts

#             # 3. Square Root of Number of Samples (SNS)
#             elif method_str == "SNS":
#                 weights = np.sqrt(counts)

#             # 4. Inverse Square Root of Number of Samples (ISNS)
#             elif method_str == "ISNS":
#                 weights = 1.0 / np.sqrt(counts)

#             # 5. Effective Number of Samples (ENS)
#             elif method_str == "ENS":
#                 effective_num = (1.0 - np.power(beta, counts)) / (1.0 - beta)
#                 weights = 1.0 / effective_num

#             else:
#                 raise ValueError(
#                     f"Unknown method '{method}'. Choose from: None, 'INS', 'SNS', 'ISNS', 'ENS'."
#                 )

#             # Normalize weights so mean weight across classes = 1.0
#             weights = weights / np.mean(weights)

#         # Convert to float tensor and move to target device
#         tensor_weight = torch.tensor(weights, dtype=torch.float32, device=device)
#         metrics_weights.append(tensor_weight)

#     return metrics_weights


def compute_metric_class_weights(
    train_dataset,
    method: str = "INS",
    beta: float = 0.999,
    device: str | torch.device = "cpu",
) -> list[torch.Tensor]:
    """Computes PyTorch tensor class weights strictly from the training dataset.

    Parameters
    ----------
    train_dataset : object
        Training dataset containing target attributes.
    method : str
        Weighting strategy: 'NONE'/'UNIFORM', 'INS', 'SNS', 'ISNS', 'ENS'.
    beta : float
        Hyperparameter for Effective Number of Samples (ENS).
    device : str or torch.device
        Target PyTorch device.
    """
    # Define mapping of metric class counts (lengths) to target dataset attribute names
    metrics_spec = [
        (len(attackVector), "attackVectors"),
        (len(attackComplexity), "attackComplexities"),
        (len(privilegesRequired), "privilegesRequireds"),
        (len(userInteraction), "userInteractions"),
        (len(scope), "scopes"),
        (len(confidentialityImpact), "confidentialityImpacts"),
        (len(integrityImpact), "integrityImpacts"),
        (len(availabilityImpact), "availabilityImpacts"),
    ]

    method_str = str(method).upper() if method is not None else "NONE"
    metrics_weights = []

    for num_classes, attr_name in metrics_spec:
        targets_arr = np.array(getattr(train_dataset, attr_name))

        if method_str in ("NONE", "UNIFORM"):
            weights = np.ones(num_classes, dtype=np.float32)

        else:
            # Count target class frequencies
            counts = np.bincount(targets_arr, minlength=num_classes).astype(np.float32)

            # Avoid division by zero for unobserved classes
            counts = np.maximum(counts, 1.0)

            # 1. Inverse of Number of Samples: 1 / N
            if method_str == "INS":
                weights = 1.0 / counts

            # 2. Square Root of Number of Samples: sqrt(N)
            elif method_str == "SNS":
                weights = np.sqrt(counts)

            # 3. Inverse Square Root of Number of Samples: 1 / sqrt(N)
            elif method_str == "ISNS":
                weights = 1.0 / np.sqrt(counts)

            # 4. Effective Number of Samples (Cui et al.): 1 / E_N
            elif method_str == "ENS":
                effective_num = (1.0 - np.power(beta, counts)) / (1.0 - beta)
                weights = 1.0 / effective_num

            else:
                raise ValueError(f"Unknown method '{method}'. Choose from: None, 'INS', 'SNS', 'ISNS', 'ENS'.")

            # Normalize so mean weight across active classes = 1.0
            weights = weights / np.mean(weights)

        tensor_weight = torch.tensor(weights, dtype=torch.float32, device=device)
        metrics_weights.append(tensor_weight)

    return metrics_weights

##################
# EARLY STOPPING #
##################
        
# https://www.geeksforgeeks.org/deep-learning/how-to-handle-overfitting-in-pytorch-models-using-early-stopping/
class EarlyStopping:
    def __init__(self, patience=5, delta=0, maximization=True):
        self.patience = patience
        self.delta = delta
        self.best_score = None
        self.best_epoch = 0
        self.early_stop = False
        self.counter = 0
        self.best_model_state = None
        self.maximization = maximization
        
    def __call__(self, ep_value, ep, model):
        if self.maximization is True:
            score =  ep_value
        else:
            score = -ep_value

        if self.best_score is None:
            self.best_score = score
            self.best_epoch = ep
            self.best_model_state = model.state_dict()
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_epoch = ep
            self.best_model_state = model.state_dict()
            self.counter = 0

    def load_best_model(self, model):
        model.load_state_dict(self.best_model_state)

# class EarlyStopping:
#     def __init__(self, patience=5, delta=0):
#         self.patience = patience
#         self.delta = delta
#         self.best_score = None
#         self.best_epoch = 0
#         self.early_stop = False
#         self.counter = 0
#         self.best_model_state = None

#     def __call__(self, val_loss, ep, model):
#         score = -val_loss

#         if self.best_score is None:
#             self.best_score = score
#             self.best_epoch = ep
#             self.best_model_state = model.state_dict()
#         elif score < self.best_score + self.delta:
#             self.counter += 1
#             if self.counter >= self.patience:
#                 self.early_stop = True
#         else:
#             self.best_score = score
#             self.best_epoch = ep
#             self.best_model_state = model.state_dict()
#             self.counter = 0

#     def load_best_model(self, model):
#         model.load_state_dict(self.best_model_state)

# # from sklearn.metrics import classification_report
# class EarlyStoppingMacroAvgF1Score:
#     def __init__(self, patience=5, delta=0):
#         self.patience = patience
#         self.delta = delta
#         self.best_score = None
#         self.best_epoch = 0
#         self.early_stop = False
#         self.counter = 0
#         self.best_model_state = None

#     def __call__(self, score, ep, model):
#         if self.best_score is None:
#             self.best_score = score
#             self.best_epoch = ep
#             self.best_model_state = model.state_dict()
#         # Se o novo score não superou o melhor score + a variação mínima (delta)
#         elif score < self.best_score + self.delta:
#             self.counter += 1
#             if self.counter >= self.patience:
#                 self.early_stop = True
#         else:
#             self.best_score = score
#             self.best_epoch = ep
#             self.best_model_state = model.state_dict()
#             self.counter = 0

#     def load_best_model(self, model):
#         model.load_state_dict(self.best_model_state)