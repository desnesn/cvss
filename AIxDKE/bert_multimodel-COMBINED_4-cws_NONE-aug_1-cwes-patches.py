#!/usr/bin/env python
# coding: utf-8



#############
# LIBRARIES #
#############

import csv
import time
import os
import pandas as pd
import pickle
import textwrap
import torch
import random
import numpy as np

from collections import Counter
from datetime import datetime, timedelta
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight

from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from typing import List

import logging
logging.disable(logging.WARNING)




###################
# INCLUDE HELPERS #
###################

get_ipython().run_line_magic('run', 'data/helper_library.py')




#####################
# CWE PREPROCESSING #
#####################

# Top-10 most frequent CWEs get individual tokens; NVD pseudo-categories
# become UNKNOWN; everything else becomes RARE.
TOP_N_CWES = 10

def build_cve_to_cwe_mapping(all_cves):
    """Build CVE-ID -> primary CWE-type mapping from raw CVE objects."""
    cwe_counter = Counter()
    cve_cwe_map = {}

    for cve in all_cves:
        cwe_name = None
        for cwe in getattr(cve, "weaknesses", []):
            if cwe.description:
                cwe_name = cwe.description[0].value
                break
        if cwe_name:
            cwe_counter[cwe_name] += 1
            cve_cwe_map[getattr(cve, 'id', '')] = cwe_name

    # Determine top-N CWEs (excluding pseudo-categories)
    real_cwes = {k: v for k, v in cwe_counter.items()
                 if k not in ('NVD-CWE-noinfo', 'NVD-CWE-Other')}
    top_cwes = set(k for k, _ in sorted(real_cwes.items(), key=lambda x: x[1], reverse=True)[:TOP_N_CWES])

    print(f"CWE Distribution (top {TOP_N_CWES}):")
    for cwe_name in sorted(top_cwes):
        print(f"  {cwe_name}: {cwe_counter[cwe_name]}")
    print(f"  NVD-CWE-noinfo: {cwe_counter.get('NVD-CWE-noinfo', 0)}")
    print(f"  NVD-CWE-Other: {cwe_counter.get('NVD-CWE-Other', 0)}")

    return cve_cwe_map, top_cwes


def get_cwe_token(cwe_name, top_cwes):
    """Map a CWE name to its grouped token."""
    if cwe_name is None:
        return "[CWE-UNKNOWN]"
    if cwe_name in ('NVD-CWE-noinfo', 'NVD-CWE-Other'):
        return "[CWE-UNKNOWN]"
    if cwe_name in top_cwes:
        return f"[{cwe_name}]"
    return "[CWE-RARE]"


def prepend_cwe_to_descriptions(ids, descriptions, cve_cwe_map, top_cwes):
    """Prepend CWE token to each description based on CVE ID."""
    new_descriptions = []
    for cve_id, desc in zip(ids, descriptions):
        cwe_name = cve_cwe_map.get(cve_id)
        token = get_cwe_token(cwe_name, top_cwes)
        new_descriptions.append(f"{token} {desc}")
    return new_descriptions




####################
# CVE DATA CLASSES #
####################

class CVEClassificationDataset(Dataset):
    def __init__(self, ids, metrics, descriptions, tokenizer, max_length):
        self.ids = ids
        self.descriptions = [clean_cve_text(desc) for desc in descriptions]
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.metrics = metrics

        self.attackVectors          = [metric.attackVector for metric in metrics]
        self.attackComplexities     = [metric.attackComplexity for metric in metrics]
        self.privilegesRequireds    = [metric.privilegesRequired for metric in metrics]
        self.userInteractions       = [metric.userInteraction for metric in metrics]
        self.scopes                 = [metric.scope for metric in metrics]
        self.confidentialityImpacts = [metric.confidentialityImpact for metric in metrics]
        self.integrityImpacts       = [metric.integrityImpact for metric in metrics]
        self.availabilityImpacts    = [metric.availabilityImpact for metric in metrics]
        self.baseSeverities         = [metric.baseSeverity for metric in metrics]

        self.attackVectors          = map_strings_to_numbers(self.attackVectors, attackVector)
        self.attackComplexities     = map_strings_to_numbers(self.attackComplexities, attackComplexity)
        self.privilegesRequireds    = map_strings_to_numbers(self.privilegesRequireds, privilegesRequired)
        self.userInteractions       = map_strings_to_numbers(self.userInteractions, userInteraction)
        self.scopes                 = map_strings_to_numbers(self.scopes, scope)
        self.confidentialityImpacts = map_strings_to_numbers(self.confidentialityImpacts, confidentialityImpact)
        self.integrityImpacts       = map_strings_to_numbers(self.integrityImpacts, integrityImpact)
        self.availabilityImpacts    = map_strings_to_numbers(self.availabilityImpacts, availabilityImpact)

        self.baseScores             = [metric.baseScore for metric in metrics]
        self.baseSeverities         = map_strings_to_numbers(self.baseSeverities, baseSeverity)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        descr = self.descriptions[idx]

        AV    = self.attackVectors[idx]
        AC    = self.attackComplexities[idx]
        PR    = self.privilegesRequireds[idx]
        UI    = self.userInteractions[idx]
        S     = self.scopes[idx]
        C     = self.confidentialityImpacts[idx]
        I     = self.integrityImpacts[idx]
        A     = self.availabilityImpacts[idx]

        BS    = self.baseScores[idx]
        B     = self.baseSeverities[idx]

        encodings = self.tokenizer(descr, return_tensors='pt', max_length=self.max_length, padding='max_length', truncation=True)

        return {'input_ids': encodings['input_ids'].flatten(),
                'attention_mask': encodings['attention_mask'].flatten(),
                'base_metrics': torch.tensor([AV, AC, PR, UI, S, C, I, A]),
                'base_severity': torch.tensor(B),
                'base_score': torch.tensor(BS, dtype=torch.float32)}




###########################
# SINGLE METRIC BERT MODEL #
###########################

class BERTSingleMetricClassifier(nn.Module):
    def __init__(self, bert_model_name: str, num_classes: int, dropout_rate: float):
        super(BERTSingleMetricClassifier, self).__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(hidden_size, num_classes)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.constant_(self.classifier.bias, 0.0)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = self.dropout(outputs.pooler_output)
        logits = self.classifier(pooled_output)
        return logits




##################
# TRAIN FUNCTION #
##################

def train_single_model(model, data_loader, optimizer, scheduler, metric_idx, class_weight, label_smooth, device):
    model.train()
    total_loss = 0

    for batch in data_loader:
        optimizer.zero_grad()

        input_ids      = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels         = batch['base_metrics'][:, metric_idx].to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)

        criterion = nn.CrossEntropyLoss(weight=class_weight, label_smoothing=label_smooth)
        loss = criterion(logits, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    return total_loss / len(data_loader)




#######################
# EVALUATION FUNCTION #
#######################

def eval_single_model(model, data_loader, metric_idx, labels_list, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels         = batch['base_metrics'][:, metric_idx].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask)

            criterion = nn.CrossEntropyLoss()
            loss = criterion(logits, labels)
            total_loss += loss.item()

            _, preds = torch.max(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    valid_loss = total_loss / len(data_loader)
    acc = accuracy_score(all_labels, all_preds)
    report = classification_report(
        all_labels, all_preds,
        labels=list(range(len(labels_list))), target_names=labels_list,
        zero_division=0, output_dict=True)
    conf_mat = confusion_matrix(all_labels, all_preds, labels=list(range(len(labels_list))))

    return valid_loss, acc, report, conf_mat, all_preds




##############################################
# COMBINED SEVERITY EVALUATION FROM 8 MODELS #
##############################################

def evaluate_combined_severity(models_dict, data_loader, device):
    for model in models_dict.values():
        model.eval()

    pred_severities = []
    real_severities = []
    pred_scores_list = []
    real_scores_list = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            base_sevs      = batch['base_severity'].to(device)
            scores         = batch['base_score'].to(device)

            pred_metrics = []
            for name in metric_names:
                logits = models_dict[name](input_ids=input_ids, attention_mask=attention_mask)
                _, preds = torch.max(logits, dim=1)
                pred_metrics.append(preds.cpu().tolist())

            for j in range(len(pred_metrics[0])):
                cvss = [row[j] for row in pred_metrics]
                cvss_string = (
                    f"CVSS:3.1/AV:{attackVector[cvss[0]][0]}"
                    f"/AC:{attackComplexity[cvss[1]][0]}"
                    f"/PR:{privilegesRequired[cvss[2]][0]}"
                    f"/UI:{userInteraction[cvss[3]][0]}"
                    f"/S:{scope[cvss[4]][0]}"
                    f"/C:{confidentialityImpact[cvss[5]][0]}"
                    f"/I:{integrityImpact[cvss[6]][0]}"
                    f"/A:{availabilityImpact[cvss[7]][0]}"
                )
                pred_cvss = CVSS3(cvss_string)
                pred_scores_list.append(pred_cvss.scores()[0])
                pred_severities.append(pred_cvss.severities()[0].upper())

            real_severities.extend(base_sevs.cpu().tolist())
            real_scores_list.extend(scores.cpu().tolist())

    pred_sev_indices = map_strings_to_numbers(pred_severities, baseSeverity)

    acc = accuracy_score(real_severities, pred_sev_indices)

    # Exclude NONE (index 0) from severity report
    class_report = classification_report(
        real_severities, pred_sev_indices,
        labels=[1, 2, 3, 4], target_names=baseSeverity[1:],
        zero_division=0, output_dict=True)

    # conf_mat = confusion_matrix(real_severities, pred_sev_indices)
    conf_mat = confusion_matrix(real_severities, pred_sev_indices, labels=list(range(len(baseSeverity))))

    # MAE between predicted and real CVSS scores
    mae = sum(abs(p - r) for p, r in zip(pred_scores_list, real_scores_list)) / len(real_scores_list)

    return acc, class_report, conf_mat, mae




####################
# PREDICT FUNCTION #
####################

def predict(description, models_dict, tokenizer, max_length, device):
    for model in models_dict.values():
        model.eval()

    encoding = tokenizer(description, return_tensors='pt', max_length=max_length, padding='max_length', truncation=True)
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    cvss = []
    with torch.no_grad():
        for name in metric_names:
            logits = models_dict[name](input_ids=input_ids, attention_mask=attention_mask)
            _, preds = torch.max(logits, dim=1)
            cvss.extend(preds.cpu().tolist())

    cvss_string = (
        f"CVSS:3.1/AV:{attackVector[cvss[0]][0]}"
        f"/AC:{attackComplexity[cvss[1]][0]}"
        f"/PR:{privilegesRequired[cvss[2]][0]}"
        f"/UI:{userInteraction[cvss[3]][0]}"
        f"/S:{scope[cvss[4]][0]}"
        f"/C:{confidentialityImpact[cvss[5]][0]}"
        f"/I:{integrityImpact[cvss[6]][0]}"
        f"/A:{availabilityImpact[cvss[7]][0]}"
    )

    pred_cvss     = CVSS3(cvss_string)
    pred_score    = pred_cvss.scores()[0]
    pred_severity = pred_cvss.severities()[0].upper()

    return pred_cvss, pred_score, pred_severity, cvss_string




#############
# GPU SETUP #
#############

os.system('cat /etc/redhat-release')
os.system('uname -r')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

print(f"Device: {device}")
print()

if(torch.cuda.is_available()):
    print(f"Device type: {device.type}")
    print(f"cuda version: {torch.version.cuda}")
    print()
    os.system('nvidia-smi')
else:
    print(f"WARNING! GPU not available")




################
# LOADING DATA #
################

date_str = "2026-10-14"
samples = 1

# Load raw CVEs for CWE extraction
with open(f"data/{date_str}/all_cves_{date_str}.data", 'rb') as file:
    all_cves = pickle.load(file)

with open(f"data/{date_str}/cvssv31_cves_{date_str}.data", 'rb') as file:
    cvssv31_cves = pickle.load(file)

with open(f"data/{date_str}/patched_cvssv31_cves_{date_str}.data", 'rb') as file:
    patched_cvssv31_cves = pickle.load(file)

# with open(f"data/{date_str}/patched_cvssv31_cves_{date_str}_patches.data", 'rb') as file:
#   cve_patches = pickle.load(cve_patches, file)

# Trained_ids, train_metrics, train_descriptions all came from patched_cvssv31_cves
# cve_cwe_map, top_cwes = build_cve_to_cwe_mapping(all_cves)
cve_cwe_map, top_cwes = build_cve_to_cwe_mapping(patched_cvssv31_cves)

# TRAIN #

with open(f"data/{date_str}/train_ids_{date_str}.data", 'rb') as file:
    train_ids = pickle.load(file)

with open(f"data/{date_str}/train_metrics_{date_str}.data", 'rb') as file:
    train_metrics = pickle.load(file)

with open(f"data/{date_str}/train_descriptions_{date_str}.data", 'rb') as file:
    train_descriptions = pickle.load(file)

with open(f"data/{date_str}/train_patch_logs_{date_str}.data", 'rb') as file:
    train_patch_logs = pickle.load(file)


with open(f"data/{date_str}/train_ids_aug_{samples}_{date_str}.data", 'rb') as file:
    train_ids_aug = pickle.load(file)

with open(f"data/{date_str}/train_metrics_aug_{samples}_{date_str}.data", 'rb') as file:
    train_metrics_aug = pickle.load(file)

with open(f"data/{date_str}/train_descriptions_aug_{samples}_{date_str}.data", 'rb') as file:
    train_descriptions_aug = pickle.load(file)

with open(f"data/{date_str}/train_patch_logs_aug_{samples}_{date_str}.data", 'rb') as file:
    train_patch_logs_aug = pickle.load(file)


# VALID #

with open(f"data/{date_str}/valid_ids_{date_str}.data", 'rb') as file:
    valid_ids = pickle.load(file)

with open(f"data/{date_str}/valid_metrics_{date_str}.data", 'rb') as file:
    valid_metrics = pickle.load(file)

with open(f"data/{date_str}/valid_descriptions_{date_str}.data", 'rb') as file:
    valid_descriptions = pickle.load(file)

with open(f"data/{date_str}/valid_patch_logs_{date_str}.data", 'rb') as file:
    valid_patch_logs = pickle.load(file)

# Validation augmentation removed: validation set uses only real CVE data

# TESTS #
with open(f"data/{date_str}/test_ids_{date_str}.data", 'rb') as file:
    test_ids = pickle.load(file)

with open(f"data/{date_str}/test_metrics_{date_str}.data", 'rb') as file:
    test_metrics = pickle.load(file)

with open(f"data/{date_str}/test_descriptions_{date_str}.data", 'rb') as file:
    test_descriptions = pickle.load(file)

with open(f"data/{date_str}/test_patch_logs_{date_str}.data", 'rb') as file:
    test_patch_logs = pickle.load(file)




##################################
# PREPEND CWE TOKENS TO TEXT    #
##################################

train_descriptions = prepend_cwe_to_descriptions(train_ids, train_descriptions, cve_cwe_map, top_cwes)
valid_descriptions = prepend_cwe_to_descriptions(valid_ids, valid_descriptions, cve_cwe_map, top_cwes)
test_descriptions  = prepend_cwe_to_descriptions(test_ids, test_descriptions, cve_cwe_map, top_cwes)

# Augmented samples share the same CVE IDs, so CWE mapping works directly
train_descriptions_aug = prepend_cwe_to_descriptions(train_ids_aug, train_descriptions_aug, cve_cwe_map, top_cwes)

# Print CWE token distribution for training data
cwe_token_counts = Counter()
for cve_id in train_ids + train_ids_aug:
    cwe_name = cve_cwe_map.get(cve_id)
    token = get_cwe_token(cwe_name, top_cwes)
    cwe_token_counts[token] += 1

print("\nCWE Token Distribution (training data):")
for token, count in sorted(cwe_token_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  {token}: {count}")




####################################
# CONCAT DESCRIPTIONS + PATCH LOGS #
####################################

PATCH_LOG_MAX_CHARS = 500

new_train_descriptions = []
for desc, patch_log in zip(train_descriptions, train_patch_logs):
    new_train_descriptions.append(desc + "\n" + patch_log[:PATCH_LOG_MAX_CHARS])

new_valid_descriptions = []
for desc, patch_log in zip(valid_descriptions, valid_patch_logs):
    new_valid_descriptions.append(desc + "\n" + patch_log[:PATCH_LOG_MAX_CHARS])

# new_test_descriptions = []
# for desc, patch_log in zip(test_descriptions, test_patch_logs):
#     new_test_descriptions.append(desc + "\n" + patch_log[:PATCH_LOG_MAX_CHARS])

valid_descriptions = new_valid_descriptions
train_descriptions = new_train_descriptions
# test_descriptions = new_test_descriptions

########################################
# CONCAT AUG DESCRIPTIONS + PATCH LOGS #
########################################

new_train_descriptions_aug = []
for desc, patch_log in zip(train_descriptions_aug, train_patch_logs_aug):
    new_train_descriptions_aug.append(desc + "\n" + patch_log[:PATCH_LOG_MAX_CHARS])

train_descriptions_aug = new_train_descriptions_aug




############
# RAW DATA #
############

print()
print("RAW")
sev_class_distribution(train_metrics, valid_metrics, train_metrics + valid_metrics)

#############################
# AUGMENT DATA REARANGEMENT #
#############################

train_ids.extend(train_ids_aug)
train_metrics.extend(train_metrics_aug)
train_descriptions.extend(train_descriptions_aug)

##############
# DATA STATS #
##############

print()
print("FINAL")
sev_class_distribution(train_metrics, valid_metrics, train_metrics + valid_metrics)




####################################
# PER-METRIC HYPERPARAMETERS TABLE #
####################################

# Per-metric hyperparameters: binary metrics get slightly higher LR and fewer epochs
per_metric_config = {
    'AV': {'num_classes': len(attackVector),          'lr': 2e-5, 'epochs': 15, 'dropout': 0.1, 'label_smoothing': 0.1, 'patience': 5},
    'AC': {'num_classes': len(attackComplexity),      'lr': 3e-5, 'epochs': 10, 'dropout': 0.1, 'label_smoothing': 0.1, 'patience': 5},
    'PR': {'num_classes': len(privilegesRequired),    'lr': 2e-5, 'epochs': 15, 'dropout': 0.1, 'label_smoothing': 0.1, 'patience': 5},
    'UI': {'num_classes': len(userInteraction),       'lr': 3e-5, 'epochs': 10, 'dropout': 0.1, 'label_smoothing': 0.1, 'patience': 5},
    'S':  {'num_classes': len(scope),                 'lr': 3e-5, 'epochs': 10, 'dropout': 0.1, 'label_smoothing': 0.1, 'patience': 5},
    'C':  {'num_classes': len(confidentialityImpact), 'lr': 2e-5, 'epochs': 15, 'dropout': 0.1, 'label_smoothing': 0.1, 'patience': 5},
    'I':  {'num_classes': len(integrityImpact),       'lr': 2e-5, 'epochs': 15, 'dropout': 0.1, 'label_smoothing': 0.1, 'patience': 5},
    'A':  {'num_classes': len(availabilityImpact),    'lr': 2e-5, 'epochs': 15, 'dropout': 0.1, 'label_smoothing': 0.1, 'patience': 5},
}

# Shared parameters
max_length = 512
batch_size = 16
bert_model_name = 'bert-base-uncased'
weight_decay = 1e-2
delta = 1e-4




##############################################
# TOKENIZER, DATASET AND DATALOADER CREATION #
##############################################

tokenizer = BertTokenizer.from_pretrained(bert_model_name)

# Add CWE special tokens so BERT learns dedicated embeddings for them
cwe_special_tokens = ['[CWE-UNKNOWN]', '[CWE-RARE]'] + [f'[{cwe}]' for cwe in sorted(top_cwes)]
tokenizer.add_special_tokens({'additional_special_tokens': cwe_special_tokens})
print(f"\nAdded {len(cwe_special_tokens)} CWE special tokens to tokenizer: {cwe_special_tokens}")

train_dataset = CVEClassificationDataset(train_ids, train_metrics, train_descriptions, tokenizer, max_length)
valid_dataset = CVEClassificationDataset(valid_ids, valid_metrics, valid_descriptions, tokenizer, max_length)

train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
valid_dataloader = DataLoader(valid_dataset, batch_size=batch_size)




########################
# WEIGHTS CALCULATIONS #
########################

# - 'NONE': Uniform weights (1.0 for all classes)
# - 'INS': Inverse of Number of Samples (1 / N)
# - 'SNS': Square Root of Number of Samples (sqrt(N))
# - 'ISNS': Inverse Square Root of Number of Samples (1 / sqrt(N))
# - 'ENS': Effective Number of Samples (Class-Balanced Loss, Cui et al.)

method = "NONE"
beta = 0.999
mws = compute_metric_class_weights(train_dataset, method, beta, device)

print(f"Normalized {method} metrics_weights:")
metrics_weights = {}
for name, mw in zip(metric_names, mws):
    metrics_weights[name] = mw
    print(f"  {name} weights: {metrics_weights[name]}")




###########################################
# TRAIN EACH METRIC MODEL SEQUENTIALLY   #
###########################################

trained_models = {}
all_train_losses = {}
all_valid_losses = {}
all_valid_accs = {}
all_reports = {}
all_conf_mats = {}
all_best_epochs = {}

total_start_time = time.perf_counter()




########################################
# TRAIN AV (Attack Vector) MODEL      #
########################################

metric_name = 'AV'
config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]
metric_idx = metric_names.index(metric_name)

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

model_AV = BERTSingleMetricClassifier(
    bert_model_name, config['num_classes'], config['dropout']
).to(device)

optimizer = torch.optim.AdamW(model_AV.parameters(), lr=config['lr'], weight_decay=weight_decay)
total_steps = len(train_dataloader) * config['epochs']
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

early_stopping = EarlyStopping(patience=config['patience'], delta=delta, maximization=True)

train_losses = []
valid_losses = []
valid_accs = []
reports = []
conf_mats = []

start_time = time.perf_counter()

for epoch in range(config['epochs']):
    print(f"  [{metric_name}] EPOCH {epoch + 1}/{config['epochs']}")

    train_loss = train_single_model(
        model_AV, train_dataloader, optimizer, scheduler,
        metric_idx, metrics_weights[metric_name], config['label_smoothing'], device
    )
    train_losses.append(train_loss)

    valid_loss, acc, report, conf_mat, _ = eval_single_model(
        model_AV, valid_dataloader, metric_idx, labels_list, device
    )
    valid_losses.append(valid_loss)
    valid_accs.append(acc)
    reports.append(report)
    conf_mats.append(conf_mat)

    macro_f1 = report.get('macro avg', {}).get('f1-score', acc)

    print(f"    TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
    print(format_classification_report(report, digits=4))
    print()

    early_stopping(macro_f1, epoch, model_AV)
    if early_stopping.early_stop:
        print(f"    Early stopping at epoch {epoch + 1}, best epoch: {early_stopping.best_epoch + 1}")
        break

end_time = time.perf_counter()
elapsed = end_time - start_time
mins, secs = divmod(elapsed, 60)

early_stopping.load_best_model(model_AV)

torch.save(model_AV.state_dict(), f"models/bert_multimodel_{metric_name}-COMBINED_4-cws_SNS-aug_8-cwes-patches.model")

trained_models[metric_name] = model_AV
all_train_losses[metric_name] = train_losses
all_valid_losses[metric_name] = valid_losses
all_valid_accs[metric_name] = valid_accs
all_reports[metric_name] = reports[early_stopping.best_epoch]
all_conf_mats[metric_name] = conf_mats[early_stopping.best_epoch]
all_best_epochs[metric_name] = early_stopping.best_epoch

print(f"  [{metric_name}] DONE in {int(mins):02}m:{int(secs):02}s | Best epoch: {early_stopping.best_epoch + 1}")
print(f"  [{metric_name}] Best report:")
print(format_classification_report(reports[early_stopping.best_epoch], digits=4))

###################################
# PER-METRIC LOSS AND ACC CURVES #
###################################

config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

num_epochs_run = len(all_train_losses[metric_name])
epochs_range = range(1, num_epochs_run + 1)

# Loss curves
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_train_losses[metric_name], marker='o', label='Train Loss')
plt.plot(epochs_range, all_valid_losses[metric_name], marker='s', label='Valid Loss')
plt.title(f"Loss over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# Accuracy curve
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_valid_accs[metric_name], marker='o', color='green', label='Valid Accuracy')
plt.title(f"Accuracy over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

best_ep     = all_best_epochs[metric_name]
train_loss  = all_train_losses[metric_name][best_ep]
valid_loss  = all_valid_losses[metric_name][best_ep]
acc         = all_valid_accs[metric_name][best_ep]
macro_f1    = all_reports[metric_name].get('macro avg', {}).get('f1-score', acc)
conf_title  = f"Confusion matrix for CVSS's base {metric_name} metric heatmap"

plot_classification_report_bar_charts(all_reports[metric_name], labels_list, metric_name, position="upper right")

plot_confusion_matrix_heatmap(all_conf_mats[metric_name], labels_list, conf_title, reverse_order=False)

print()
print(f"BEST EPOCH FOR {metric_name}: {best_ep+1}")
print(f"TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
print(format_classification_report(all_reports[metric_name], digits=4))




########################################
# TRAIN AC (Attack Complexity) MODEL   #
########################################

metric_name = 'AC'
config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]
metric_idx = metric_names.index(metric_name)

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

model_AC = BERTSingleMetricClassifier(
    bert_model_name, config['num_classes'], config['dropout']
).to(device)

optimizer = torch.optim.AdamW(model_AC.parameters(), lr=config['lr'], weight_decay=weight_decay)
total_steps = len(train_dataloader) * config['epochs']
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

early_stopping = EarlyStopping(patience=config['patience'], delta=delta, maximization=True)

train_losses = []
valid_losses = []
valid_accs = []
reports = []
conf_mats = []

start_time = time.perf_counter()

for epoch in range(config['epochs']):
    print(f"  [{metric_name}] EPOCH {epoch + 1}/{config['epochs']}")

    train_loss = train_single_model(
        model_AC, train_dataloader, optimizer, scheduler,
        metric_idx, metrics_weights[metric_name], config['label_smoothing'], device
    )
    train_losses.append(train_loss)

    valid_loss, acc, report, conf_mat, _ = eval_single_model(
        model_AC, valid_dataloader, metric_idx, labels_list, device
    )
    valid_losses.append(valid_loss)
    valid_accs.append(acc)
    reports.append(report)
    conf_mats.append(conf_mat)

    macro_f1 = report.get('macro avg', {}).get('f1-score', acc)

    print(f"    TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
    print(format_classification_report(report, digits=4))
    print()

    early_stopping(macro_f1, epoch, model_AC)
    if early_stopping.early_stop:
        print(f"    Early stopping at epoch {epoch + 1}, best epoch: {early_stopping.best_epoch + 1}")
        break

end_time = time.perf_counter()
elapsed = end_time - start_time
mins, secs = divmod(elapsed, 60)

early_stopping.load_best_model(model_AC)

torch.save(model_AC.state_dict(), f"models/bert_multimodel_{metric_name}-COMBINED_4-cws_SNS-aug_8-cwes-patches.model")

trained_models[metric_name] = model_AC
all_train_losses[metric_name] = train_losses
all_valid_losses[metric_name] = valid_losses
all_valid_accs[metric_name] = valid_accs
all_reports[metric_name] = reports[early_stopping.best_epoch]
all_conf_mats[metric_name] = conf_mats[early_stopping.best_epoch]
all_best_epochs[metric_name] = early_stopping.best_epoch

print(f"  [{metric_name}] DONE in {int(mins):02}m:{int(secs):02}s | Best epoch: {early_stopping.best_epoch + 1}")
print(f"  [{metric_name}] Best report:")
print(format_classification_report(reports[early_stopping.best_epoch], digits=4))

###################################
# PER-METRIC LOSS AND ACC CURVES #
###################################

config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

num_epochs_run = len(all_train_losses[metric_name])
epochs_range = range(1, num_epochs_run + 1)

# Loss curves
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_train_losses[metric_name], marker='o', label='Train Loss')
plt.plot(epochs_range, all_valid_losses[metric_name], marker='s', label='Valid Loss')
plt.title(f"Loss over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# Accuracy curve
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_valid_accs[metric_name], marker='o', color='green', label='Valid Accuracy')
plt.title(f"Accuracy over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

best_ep     = all_best_epochs[metric_name]
train_loss  = all_train_losses[metric_name][best_ep]
valid_loss  = all_valid_losses[metric_name][best_ep]
acc         = all_valid_accs[metric_name][best_ep]
macro_f1    = all_reports[metric_name].get('macro avg', {}).get('f1-score', acc)
conf_title  = f"Confusion matrix for CVSS's base {metric_name} metric heatmap"

plot_classification_report_bar_charts(all_reports[metric_name], labels_list, metric_name, position="upper right")

plot_confusion_matrix_heatmap(all_conf_mats[metric_name], labels_list, conf_title, reverse_order=False)

print()
print(f"BEST EPOCH FOR {metric_name}: {best_ep+1}")
print(f"TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
print(format_classification_report(all_reports[metric_name], digits=4))




########################################
# TRAIN PR (Privileges Required) MODEL #
########################################

metric_name = 'PR'
config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]
metric_idx = metric_names.index(metric_name)

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

model_PR = BERTSingleMetricClassifier(
    bert_model_name, config['num_classes'], config['dropout']
).to(device)

optimizer = torch.optim.AdamW(model_PR.parameters(), lr=config['lr'], weight_decay=weight_decay)
total_steps = len(train_dataloader) * config['epochs']
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

early_stopping = EarlyStopping(patience=config['patience'], delta=delta, maximization=True)

train_losses = []
valid_losses = []
valid_accs = []
reports = []
conf_mats = []

start_time = time.perf_counter()

for epoch in range(config['epochs']):
    print(f"  [{metric_name}] EPOCH {epoch + 1}/{config['epochs']}")

    train_loss = train_single_model(
        model_PR, train_dataloader, optimizer, scheduler,
        metric_idx, metrics_weights[metric_name], config['label_smoothing'], device
    )
    train_losses.append(train_loss)

    valid_loss, acc, report, conf_mat, _ = eval_single_model(
        model_PR, valid_dataloader, metric_idx, labels_list, device
    )
    valid_losses.append(valid_loss)
    valid_accs.append(acc)
    reports.append(report)
    conf_mats.append(conf_mat)

    macro_f1 = report.get('macro avg', {}).get('f1-score', acc)

    print(f"    TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
    print(format_classification_report(report, digits=4))
    print()

    early_stopping(macro_f1, epoch, model_PR)
    if early_stopping.early_stop:
        print(f"    Early stopping at epoch {epoch + 1}, best epoch: {early_stopping.best_epoch + 1}")
        break

end_time = time.perf_counter()
elapsed = end_time - start_time
mins, secs = divmod(elapsed, 60)

early_stopping.load_best_model(model_PR)

torch.save(model_PR.state_dict(), f"models/bert_multimodel_{metric_name}-COMBINED_4-cws_SNS-aug_8-cwes-patches.model")

trained_models[metric_name] = model_PR
all_train_losses[metric_name] = train_losses
all_valid_losses[metric_name] = valid_losses
all_valid_accs[metric_name] = valid_accs
all_reports[metric_name] = reports[early_stopping.best_epoch]
all_conf_mats[metric_name] = conf_mats[early_stopping.best_epoch]
all_best_epochs[metric_name] = early_stopping.best_epoch

print(f"  [{metric_name}] DONE in {int(mins):02}m:{int(secs):02}s | Best epoch: {early_stopping.best_epoch + 1}")
print(f"  [{metric_name}] Best report:")
print(format_classification_report(reports[early_stopping.best_epoch], digits=4))

###################################
# PER-METRIC LOSS AND ACC CURVES #
###################################

config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

num_epochs_run = len(all_train_losses[metric_name])
epochs_range = range(1, num_epochs_run + 1)

# Loss curves
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_train_losses[metric_name], marker='o', label='Train Loss')
plt.plot(epochs_range, all_valid_losses[metric_name], marker='s', label='Valid Loss')
plt.title(f"Loss over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# Accuracy curve
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_valid_accs[metric_name], marker='o', color='green', label='Valid Accuracy')
plt.title(f"Accuracy over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

best_ep     = all_best_epochs[metric_name]
train_loss  = all_train_losses[metric_name][best_ep]
valid_loss  = all_valid_losses[metric_name][best_ep]
acc         = all_valid_accs[metric_name][best_ep]
macro_f1    = all_reports[metric_name].get('macro avg', {}).get('f1-score', acc)
conf_title  = f"Confusion matrix for CVSS's base {metric_name} metric heatmap"

plot_classification_report_bar_charts(all_reports[metric_name], labels_list, metric_name, position="upper right")

plot_confusion_matrix_heatmap(all_conf_mats[metric_name], labels_list, conf_title, reverse_order=False)

print()
print(f"BEST EPOCH FOR {metric_name}: {best_ep+1}")
print(f"TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
print(format_classification_report(all_reports[metric_name], digits=4))




########################################
# TRAIN UI (User Interaction) MODEL    #
########################################

metric_name = 'UI'
config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]
metric_idx = metric_names.index(metric_name)

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

model_UI = BERTSingleMetricClassifier(
    bert_model_name, config['num_classes'], config['dropout']
).to(device)

optimizer = torch.optim.AdamW(model_UI.parameters(), lr=config['lr'], weight_decay=weight_decay)
total_steps = len(train_dataloader) * config['epochs']
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

early_stopping = EarlyStopping(patience=config['patience'], delta=delta, maximization=True)

train_losses = []
valid_losses = []
valid_accs = []
reports = []
conf_mats = []

start_time = time.perf_counter()

for epoch in range(config['epochs']):
    print(f"  [{metric_name}] EPOCH {epoch + 1}/{config['epochs']}")

    train_loss = train_single_model(
        model_UI, train_dataloader, optimizer, scheduler,
        metric_idx, metrics_weights[metric_name], config['label_smoothing'], device
    )
    train_losses.append(train_loss)

    valid_loss, acc, report, conf_mat, _ = eval_single_model(
        model_UI, valid_dataloader, metric_idx, labels_list, device
    )
    valid_losses.append(valid_loss)
    valid_accs.append(acc)
    reports.append(report)
    conf_mats.append(conf_mat)

    macro_f1 = report.get('macro avg', {}).get('f1-score', acc)

    print(f"    TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
    print(format_classification_report(report, digits=4))
    print()

    early_stopping(macro_f1, epoch, model_UI)
    if early_stopping.early_stop:
        print(f"    Early stopping at epoch {epoch + 1}, best epoch: {early_stopping.best_epoch + 1}")
        break

end_time = time.perf_counter()
elapsed = end_time - start_time
mins, secs = divmod(elapsed, 60)

early_stopping.load_best_model(model_UI)

torch.save(model_UI.state_dict(), f"models/bert_multimodel_{metric_name}-COMBINED_4-cws_SNS-aug_8-cwes-patches.model")

trained_models[metric_name] = model_UI
all_train_losses[metric_name] = train_losses
all_valid_losses[metric_name] = valid_losses
all_valid_accs[metric_name] = valid_accs
all_reports[metric_name] = reports[early_stopping.best_epoch]
all_conf_mats[metric_name] = conf_mats[early_stopping.best_epoch]
all_best_epochs[metric_name] = early_stopping.best_epoch

print(f"  [{metric_name}] DONE in {int(mins):02}m:{int(secs):02}s | Best epoch: {early_stopping.best_epoch + 1}")
print(f"  [{metric_name}] Best report:")
print(format_classification_report(reports[early_stopping.best_epoch], digits=4))

###################################
# PER-METRIC LOSS AND ACC CURVES #
###################################

config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

num_epochs_run = len(all_train_losses[metric_name])
epochs_range = range(1, num_epochs_run + 1)

# Loss curves
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_train_losses[metric_name], marker='o', label='Train Loss')
plt.plot(epochs_range, all_valid_losses[metric_name], marker='s', label='Valid Loss')
plt.title(f"Loss over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# Accuracy curve
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_valid_accs[metric_name], marker='o', color='green', label='Valid Accuracy')
plt.title(f"Accuracy over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

best_ep     = all_best_epochs[metric_name]
train_loss  = all_train_losses[metric_name][best_ep]
valid_loss  = all_valid_losses[metric_name][best_ep]
acc         = all_valid_accs[metric_name][best_ep]
macro_f1    = all_reports[metric_name].get('macro avg', {}).get('f1-score', acc)
conf_title  = f"Confusion matrix for CVSS's base {metric_name} metric heatmap"

plot_classification_report_bar_charts(all_reports[metric_name], labels_list, metric_name, position="upper right")

plot_confusion_matrix_heatmap(all_conf_mats[metric_name], labels_list, conf_title, reverse_order=False)

print()
print(f"BEST EPOCH FOR {metric_name}: {best_ep+1}")
print(f"TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
print(format_classification_report(all_reports[metric_name], digits=4))




########################################
# TRAIN S (Scope) MODEL               #
########################################

metric_name = 'S'
config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]
metric_idx = metric_names.index(metric_name)

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

model_S = BERTSingleMetricClassifier(
    bert_model_name, config['num_classes'], config['dropout']
).to(device)

optimizer = torch.optim.AdamW(model_S.parameters(), lr=config['lr'], weight_decay=weight_decay)
total_steps = len(train_dataloader) * config['epochs']
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

early_stopping = EarlyStopping(patience=config['patience'], delta=delta, maximization=True)

train_losses = []
valid_losses = []
valid_accs = []
reports = []
conf_mats = []

start_time = time.perf_counter()

for epoch in range(config['epochs']):
    print(f"  [{metric_name}] EPOCH {epoch + 1}/{config['epochs']}")

    train_loss = train_single_model(
        model_S, train_dataloader, optimizer, scheduler,
        metric_idx, metrics_weights[metric_name], config['label_smoothing'], device
    )
    train_losses.append(train_loss)

    valid_loss, acc, report, conf_mat, _ = eval_single_model(
        model_S, valid_dataloader, metric_idx, labels_list, device
    )
    valid_losses.append(valid_loss)
    valid_accs.append(acc)
    reports.append(report)
    conf_mats.append(conf_mat)

    macro_f1 = report.get('macro avg', {}).get('f1-score', acc)

    print(f"    TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
    print(format_classification_report(report, digits=4))
    print()

    early_stopping(macro_f1, epoch, model_S)
    if early_stopping.early_stop:
        print(f"    Early stopping at epoch {epoch + 1}, best epoch: {early_stopping.best_epoch + 1}")
        break

end_time = time.perf_counter()
elapsed = end_time - start_time
mins, secs = divmod(elapsed, 60)

early_stopping.load_best_model(model_S)

torch.save(model_S.state_dict(), f"models/bert_multimodel_{metric_name}-COMBINED_4-cws_SNS-aug_8-cwes-patches.model")

trained_models[metric_name] = model_S
all_train_losses[metric_name] = train_losses
all_valid_losses[metric_name] = valid_losses
all_valid_accs[metric_name] = valid_accs
all_reports[metric_name] = reports[early_stopping.best_epoch]
all_conf_mats[metric_name] = conf_mats[early_stopping.best_epoch]
all_best_epochs[metric_name] = early_stopping.best_epoch

print(f"  [{metric_name}] DONE in {int(mins):02}m:{int(secs):02}s | Best epoch: {early_stopping.best_epoch + 1}")
print(f"  [{metric_name}] Best report:")
print(format_classification_report(reports[early_stopping.best_epoch], digits=4))

###################################
# PER-METRIC LOSS AND ACC CURVES #
###################################

config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

num_epochs_run = len(all_train_losses[metric_name])
epochs_range = range(1, num_epochs_run + 1)

# Loss curves
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_train_losses[metric_name], marker='o', label='Train Loss')
plt.plot(epochs_range, all_valid_losses[metric_name], marker='s', label='Valid Loss')
plt.title(f"Loss over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# Accuracy curve
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_valid_accs[metric_name], marker='o', color='green', label='Valid Accuracy')
plt.title(f"Accuracy over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

best_ep     = all_best_epochs[metric_name]
train_loss  = all_train_losses[metric_name][best_ep]
valid_loss  = all_valid_losses[metric_name][best_ep]
acc         = all_valid_accs[metric_name][best_ep]
macro_f1    = all_reports[metric_name].get('macro avg', {}).get('f1-score', acc)
conf_title  = f"Confusion matrix for CVSS's base {metric_name} metric heatmap"

plot_classification_report_bar_charts(all_reports[metric_name], labels_list, metric_name, position="upper right")

plot_confusion_matrix_heatmap(all_conf_mats[metric_name], labels_list, conf_title, reverse_order=False)

print()
print(f"BEST EPOCH FOR {metric_name}: {best_ep+1}")
print(f"TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
print(format_classification_report(all_reports[metric_name], digits=4))




################################################
# TRAIN C (Confidentiality Impact) MODEL       #
################################################

metric_name = 'C'
config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]
metric_idx = metric_names.index(metric_name)

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

model_C = BERTSingleMetricClassifier(
    bert_model_name, config['num_classes'], config['dropout']
).to(device)

optimizer = torch.optim.AdamW(model_C.parameters(), lr=config['lr'], weight_decay=weight_decay)
total_steps = len(train_dataloader) * config['epochs']
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

early_stopping = EarlyStopping(patience=config['patience'], delta=delta, maximization=True)

train_losses = []
valid_losses = []
valid_accs = []
reports = []
conf_mats = []

start_time = time.perf_counter()

for epoch in range(config['epochs']):
    print(f"  [{metric_name}] EPOCH {epoch + 1}/{config['epochs']}")

    train_loss = train_single_model(
        model_C, train_dataloader, optimizer, scheduler,
        metric_idx, metrics_weights[metric_name], config['label_smoothing'], device
    )
    train_losses.append(train_loss)

    valid_loss, acc, report, conf_mat, _ = eval_single_model(
        model_C, valid_dataloader, metric_idx, labels_list, device
    )
    valid_losses.append(valid_loss)
    valid_accs.append(acc)
    reports.append(report)
    conf_mats.append(conf_mat)

    macro_f1 = report.get('macro avg', {}).get('f1-score', acc)

    print(f"    TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
    print(format_classification_report(report, digits=4))
    print()

    early_stopping(macro_f1, epoch, model_C)
    if early_stopping.early_stop:
        print(f"    Early stopping at epoch {epoch + 1}, best epoch: {early_stopping.best_epoch + 1}")
        break

end_time = time.perf_counter()
elapsed = end_time - start_time
mins, secs = divmod(elapsed, 60)

early_stopping.load_best_model(model_C)

torch.save(model_C.state_dict(), f"models/bert_multimodel_{metric_name}-COMBINED_4-cws_SNS-aug_8-cwes-patches.model")

trained_models[metric_name] = model_C
all_train_losses[metric_name] = train_losses
all_valid_losses[metric_name] = valid_losses
all_valid_accs[metric_name] = valid_accs
all_reports[metric_name] = reports[early_stopping.best_epoch]
all_conf_mats[metric_name] = conf_mats[early_stopping.best_epoch]
all_best_epochs[metric_name] = early_stopping.best_epoch

print(f"  [{metric_name}] DONE in {int(mins):02}m:{int(secs):02}s | Best epoch: {early_stopping.best_epoch + 1}")
print(f"  [{metric_name}] Best report:")
print(format_classification_report(reports[early_stopping.best_epoch], digits=4))

###################################
# PER-METRIC LOSS AND ACC CURVES #
###################################

config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

num_epochs_run = len(all_train_losses[metric_name])
epochs_range = range(1, num_epochs_run + 1)

# Loss curves
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_train_losses[metric_name], marker='o', label='Train Loss')
plt.plot(epochs_range, all_valid_losses[metric_name], marker='s', label='Valid Loss')
plt.title(f"Loss over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# Accuracy curve
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_valid_accs[metric_name], marker='o', color='green', label='Valid Accuracy')
plt.title(f"Accuracy over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

best_ep     = all_best_epochs[metric_name]
train_loss  = all_train_losses[metric_name][best_ep]
valid_loss  = all_valid_losses[metric_name][best_ep]
acc         = all_valid_accs[metric_name][best_ep]
macro_f1    = all_reports[metric_name].get('macro avg', {}).get('f1-score', acc)
conf_title  = f"Confusion matrix for CVSS's base {metric_name} metric heatmap"

plot_classification_report_bar_charts(all_reports[metric_name], labels_list, metric_name, position="upper right")

plot_confusion_matrix_heatmap(all_conf_mats[metric_name], labels_list, conf_title, reverse_order=False)

print()
print(f"BEST EPOCH FOR {metric_name}: {best_ep+1}")
print(f"TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
print(format_classification_report(all_reports[metric_name], digits=4))




########################################
# TRAIN I (Integrity Impact) MODEL     #
########################################

metric_name = 'I'
config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]
metric_idx = metric_names.index(metric_name)

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

model_I = BERTSingleMetricClassifier(
    bert_model_name, config['num_classes'], config['dropout']
).to(device)

optimizer = torch.optim.AdamW(model_I.parameters(), lr=config['lr'], weight_decay=weight_decay)
total_steps = len(train_dataloader) * config['epochs']
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

early_stopping = EarlyStopping(patience=config['patience'], delta=delta, maximization=True)

train_losses = []
valid_losses = []
valid_accs = []
reports = []
conf_mats = []

start_time = time.perf_counter()

for epoch in range(config['epochs']):
    print(f"  [{metric_name}] EPOCH {epoch + 1}/{config['epochs']}")

    train_loss = train_single_model(
        model_I, train_dataloader, optimizer, scheduler,
        metric_idx, metrics_weights[metric_name], config['label_smoothing'], device
    )
    train_losses.append(train_loss)

    valid_loss, acc, report, conf_mat, _ = eval_single_model(
        model_I, valid_dataloader, metric_idx, labels_list, device
    )
    valid_losses.append(valid_loss)
    valid_accs.append(acc)
    reports.append(report)
    conf_mats.append(conf_mat)

    macro_f1 = report.get('macro avg', {}).get('f1-score', acc)

    print(f"    TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
    print(format_classification_report(report, digits=4))
    print()

    early_stopping(macro_f1, epoch, model_I)
    if early_stopping.early_stop:
        print(f"    Early stopping at epoch {epoch + 1}, best epoch: {early_stopping.best_epoch + 1}")
        break

end_time = time.perf_counter()
elapsed = end_time - start_time
mins, secs = divmod(elapsed, 60)

early_stopping.load_best_model(model_I)

torch.save(model_I.state_dict(), f"models/bert_multimodel_{metric_name}-COMBINED_4-cws_SNS-aug_8-cwes-patches.model")

trained_models[metric_name] = model_I
all_train_losses[metric_name] = train_losses
all_valid_losses[metric_name] = valid_losses
all_valid_accs[metric_name] = valid_accs
all_reports[metric_name] = reports[early_stopping.best_epoch]
all_conf_mats[metric_name] = conf_mats[early_stopping.best_epoch]
all_best_epochs[metric_name] = early_stopping.best_epoch

print(f"  [{metric_name}] DONE in {int(mins):02}m:{int(secs):02}s | Best epoch: {early_stopping.best_epoch + 1}")
print(f"  [{metric_name}] Best report:")
print(format_classification_report(reports[early_stopping.best_epoch], digits=4))

###################################
# PER-METRIC LOSS AND ACC CURVES #
###################################

config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

num_epochs_run = len(all_train_losses[metric_name])
epochs_range = range(1, num_epochs_run + 1)

# Loss curves
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_train_losses[metric_name], marker='o', label='Train Loss')
plt.plot(epochs_range, all_valid_losses[metric_name], marker='s', label='Valid Loss')
plt.title(f"Loss over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# Accuracy curve
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_valid_accs[metric_name], marker='o', color='green', label='Valid Accuracy')
plt.title(f"Accuracy over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

best_ep     = all_best_epochs[metric_name]
train_loss  = all_train_losses[metric_name][best_ep]
valid_loss  = all_valid_losses[metric_name][best_ep]
acc         = all_valid_accs[metric_name][best_ep]
macro_f1    = all_reports[metric_name].get('macro avg', {}).get('f1-score', acc)
conf_title  = f"Confusion matrix for CVSS's base {metric_name} metric heatmap"

plot_classification_report_bar_charts(all_reports[metric_name], labels_list, metric_name, position="upper right")

plot_confusion_matrix_heatmap(all_conf_mats[metric_name], labels_list, conf_title, reverse_order=False)

print()
print(f"BEST EPOCH FOR {metric_name}: {best_ep+1}")
print(f"TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
print(format_classification_report(all_reports[metric_name], digits=4))




############################################
# TRAIN A (Availability Impact) MODEL     #
############################################

metric_name = 'A'
config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]
metric_idx = metric_names.index(metric_name)

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

model_A = BERTSingleMetricClassifier(
    bert_model_name, config['num_classes'], config['dropout']
).to(device)

optimizer = torch.optim.AdamW(model_A.parameters(), lr=config['lr'], weight_decay=weight_decay)
total_steps = len(train_dataloader) * config['epochs']
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

early_stopping = EarlyStopping(patience=config['patience'], delta=delta, maximization=True)

train_losses = []
valid_losses = []
valid_accs = []
reports = []
conf_mats = []

start_time = time.perf_counter()

for epoch in range(config['epochs']):
    print(f"  [{metric_name}] EPOCH {epoch + 1}/{config['epochs']}")

    train_loss = train_single_model(
        model_A, train_dataloader, optimizer, scheduler,
        metric_idx, metrics_weights[metric_name], config['label_smoothing'], device
    )
    train_losses.append(train_loss)

    valid_loss, acc, report, conf_mat, _ = eval_single_model(
        model_A, valid_dataloader, metric_idx, labels_list, device
    )
    valid_losses.append(valid_loss)
    valid_accs.append(acc)
    reports.append(report)
    conf_mats.append(conf_mat)

    macro_f1 = report.get('macro avg', {}).get('f1-score', acc)

    print(f"    TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
    print(format_classification_report(report, digits=4))
    print()

    early_stopping(macro_f1, epoch, model_A)
    if early_stopping.early_stop:
        print(f"    Early stopping at epoch {epoch + 1}, best epoch: {early_stopping.best_epoch + 1}")
        break

end_time = time.perf_counter()
elapsed = end_time - start_time
mins, secs = divmod(elapsed, 60)

early_stopping.load_best_model(model_A)

torch.save(model_A.state_dict(), f"models/bert_multimodel_{metric_name}-COMBINED_4-cws_SNS-aug_8-cwes-patches.model")

trained_models[metric_name] = model_A
all_train_losses[metric_name] = train_losses
all_valid_losses[metric_name] = valid_losses
all_valid_accs[metric_name] = valid_accs
all_reports[metric_name] = reports[early_stopping.best_epoch]
all_conf_mats[metric_name] = conf_mats[early_stopping.best_epoch]
all_best_epochs[metric_name] = early_stopping.best_epoch

print(f"  [{metric_name}] DONE in {int(mins):02}m:{int(secs):02}s | Best epoch: {early_stopping.best_epoch + 1}")
print(f"  [{metric_name}] Best report:")
print(format_classification_report(reports[early_stopping.best_epoch], digits=4))

total_end_time = time.perf_counter()
total_elapsed = total_end_time - total_start_time
total_mins, total_secs = divmod(total_elapsed, 60)
total_hours, total_mins = divmod(total_mins, 60)

print()
print(f"TOTAL TRAINING TIME ON ({device}): {int(total_hours):02}h:{int(total_mins):02}m:{int(total_secs):02}s")

###################################
# PER-METRIC LOSS AND ACC CURVES #
###################################

config = per_metric_config[metric_name]
labels_list = metric_label_maps[metric_name]

print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
print()
print("=" * (len(print_str)+4))
print(f"= {print_str} =")
print("=" * (len(print_str)+4))

num_epochs_run = len(all_train_losses[metric_name])
epochs_range = range(1, num_epochs_run + 1)

# Loss curves
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_train_losses[metric_name], marker='o', label='Train Loss')
plt.plot(epochs_range, all_valid_losses[metric_name], marker='s', label='Valid Loss')
plt.title(f"Loss over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# Accuracy curve
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, all_valid_accs[metric_name], marker='o', color='green', label='Valid Accuracy')
plt.title(f"Accuracy over Epochs for {metric_name} base metric", fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

best_ep     = all_best_epochs[metric_name]
train_loss  = all_train_losses[metric_name][best_ep]
valid_loss  = all_valid_losses[metric_name][best_ep]
acc         = all_valid_accs[metric_name][best_ep]
macro_f1    = all_reports[metric_name].get('macro avg', {}).get('f1-score', acc)
conf_title  = f"Confusion matrix for CVSS's base {metric_name} metric heatmap"

plot_classification_report_bar_charts(all_reports[metric_name], labels_list, metric_name, position="upper right")

plot_confusion_matrix_heatmap(all_conf_mats[metric_name], labels_list, conf_title, reverse_order=False)

print()
print(f"BEST EPOCH FOR {metric_name}: {best_ep+1}")
print(f"TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
print(format_classification_report(all_reports[metric_name], digits=4))




###################################
# PER-METRIC LOSS AND ACC CURVES #
###################################

# for metric_name in metric_names:

#     config = per_metric_config[metric_name]
#     labels_list = metric_label_maps[metric_name]

#     print_str = f"{metric_name} DATA ({config['num_classes']} classes: {labels_list})"
#     print()
#     print("=" * (len(print_str)+4))
#     print(f"= {print_str} =")
#     print("=" * (len(print_str)+4))

#     num_epochs_run = len(all_train_losses[metric_name])
#     epochs_range = range(1, num_epochs_run + 1)

#     # Loss curves
#     plt.figure(figsize=(10, 5))
#     plt.plot(epochs_range, all_train_losses[metric_name], marker='o', label='Train Loss')
#     plt.plot(epochs_range, all_valid_losses[metric_name], marker='s', label='Valid Loss')
#     plt.title(f"Loss over Epochs for {metric_name} base metric", fontsize=14)
#     plt.xlabel('Epoch')
#     plt.ylabel('Loss')
#     plt.xticks(epochs_range)
#     plt.legend()
#     plt.grid(True, linestyle='--', alpha=0.6)
#     plt.tight_layout()
#     plt.show()

#     # Accuracy curve
#     plt.figure(figsize=(10, 5))
#     plt.plot(epochs_range, all_valid_accs[metric_name], marker='o', color='green', label='Valid Accuracy')
#     plt.title(f"Accuracy over Epochs for {metric_name} base metric", fontsize=14)
#     plt.xlabel('Epoch')
#     plt.ylabel('Accuracy')
#     plt.xticks(epochs_range)
#     plt.legend()
#     plt.grid(True, linestyle='--', alpha=0.6)
#     plt.tight_layout()
#     plt.show()

#     best_ep     = all_best_epochs[metric_name]
#     train_loss  = all_train_losses[metric_name][best_ep]
#     valid_loss  = all_valid_losses[metric_name][best_ep]
#     acc         = all_valid_accs[metric_name][best_ep]
#     macro_f1    = all_reports[metric_name].get('macro avg', {}).get('f1-score', acc)
#     conf_title  = f"Confusion matrix for CVSS's base {metric_name} metric heatmap"

#     plot_classification_report_bar_charts(all_reports[metric_name], labels_list, metric_name, position="upper right")

#     plot_confusion_matrix_heatmap(all_conf_mats[metric_name], labels_list, conf_title, reverse_order=False)

#     print()
#     print(f"BEST EPOCH FOR {metric_name}: {best_ep+1}")
#     print(f"TRAIN LOSS: {train_loss:.4f} | VALID LOSS: {valid_loss:.4f} | ACC: {acc:.4f} | MACRO F1: {macro_f1:.4f}")
#     print(format_classification_report(all_reports[metric_name], digits=4))




################################
# COMBINED SEVERITY EVALUATION #
################################

acc, sev_report, sev_conf_mat, mae = evaluate_combined_severity(trained_models, valid_dataloader, device)




################################
# COMBINED SEVERITY EVALUATION #
################################

print()
print("=" * 80)
print("COMBINED SEVERITY EVALUATION (from 8 independent models)")
print("=" * 80)

print(f"SEVERITY ACCURACY: {acc:.4f}")
print(f"CVSS SCORE MAE: {mae:.4f}")

print(format_classification_report(sev_report, digits=4))

# Plot severity bar chart
plot_classification_report_bar_charts(sev_report, baseSeverity[1:], "Base Severity", position="upper right")

# Plot severity confusion matrix
plot_confusion_matrix_heatmap(sev_conf_mat, baseSeverity, reverse_order=False)




############################
# PER-METRIC LATEX RESULTS #
############################

print()
print("=" * 80)
print("LATEX TABLE: SEVERITY RESULTS")
print("=" * 80)
print(format_severity_latex_table(sev_report, digits=4))

print()
print("=" * 80)
print("LATEX TABLE: PER-METRIC RESULTS")
print("=" * 80)
print(format_per_metric_latex_table(all_reports, digits=4))

print()
print("=" * 80)
print("PER-METRIC SUMMARY")
print("=" * 80)
for name in metric_names:
    r = all_reports[name]
    macro = r.get('macro avg', {})
    print(f"  {name}: Acc={r.get('accuracy', 0):.4f} | P={macro.get('precision', 0):.4f} | R={macro.get('recall', 0):.4f} | F1={macro.get('f1-score', 0):.4f} | Best Epoch={all_best_epochs[name] + 1}")




#####################
## TEST PREDICTION ##
#####################

for test_id, test_metric, test_description in zip(test_ids, test_metrics, test_descriptions):

    pred_cvss, pred_score, pred_severity, pred_string = predict(test_description, trained_models, tokenizer, max_length, device)

    print('#' * (len(test_id) + 6))
    print(f"## {test_id} ##")
    print('#' * (len(test_id) + 6))
    print()

    wrapped_description = textwrap.fill(test_description, width=75)

    print(f"CVE DESCRIPTION:\n{wrapped_description}")
    print()
    print("-------------------")
    print("-- ORIGINAL CVSS --")
    print("-------------------")
    print()
    print(f"ORIGINAL BASE SCORE: {test_metric.baseScore}")
    print(f"ORIGINAL SEVERITY: '{test_metric.baseSeverity}'")
    print_cvssv31(test_metric, "ORIGINAL METRICS:")
    print(f"ORIGINAL STRING: '{test_metric.vectorString}'")
    print()
    print("--------------------")
    print("-- PREDICTED CVSS --")
    print("--------------------")
    print()
    print(f"PREDICTED BASE SCORE: {pred_score}")
    print(f"PREDICTED SEVERITY: '{pred_severity}'")
    print_cvssv31(pred_cvss, "PREDICTED METRICS:")
    print(f"PREDICTED STRING: '{pred_string}'")

    print()

