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




##############
# BERT MODEL #
##############

class BERTMultiTaskClassifier(nn.Module):
    def __init__(self, bert_model_name: str, cve_output_sizes: List[int], dropout_rate: float):
        super(BERTMultiTaskClassifier, self).__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        hidden_size = self.bert.config.hidden_size

        self.dropout = nn.Dropout(dropout_rate)

        self.AV = nn.Linear(hidden_size, cve_output_sizes[1])
        self.AC = nn.Linear(hidden_size, cve_output_sizes[2])
        self.PR = nn.Linear(hidden_size, cve_output_sizes[3])
        self.UI = nn.Linear(hidden_size, cve_output_sizes[4])
        self.S  = nn.Linear(hidden_size, cve_output_sizes[5])
        self.C  = nn.Linear(hidden_size, cve_output_sizes[6])
        self.I  = nn.Linear(hidden_size, cve_output_sizes[7])
        self.A  = nn.Linear(hidden_size, cve_output_sizes[8])

        self._init_custom_weights()

    def _init_custom_weights(self):
        custom_heads = [self.AV, self.AC, self.PR, self.UI, self.S, self.C, self.I, self.A]
        for module in custom_heads:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)

    def forward(self, input_ids, attention_mask):
        outputs       = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = self.dropout(outputs.pooler_output)

        logits_AV   = self.AV(pooled_output)
        logits_AC   = self.AC(pooled_output)
        logits_PR   = self.PR(pooled_output)
        logits_UI   = self.UI(pooled_output)
        logits_S    = self.S(pooled_output)
        logits_C    = self.C(pooled_output)
        logits_I    = self.I(pooled_output)
        logits_A    = self.A(pooled_output)

        return [logits_AV, logits_AC, logits_PR, logits_UI, logits_S, logits_C, logits_I, logits_A]




##################
# TRAIN FUNCTION #
##################

def train_loop(model, data_loader, optimizer, scheduler, metrics_weights, label_smooth, device):
    model.train()

    total_loss         = 0
    total_loss_scores  = 0
    total_loss_metrics = 0

    for batch in data_loader:

        pred_metrics = []

        optimizer.zero_grad()

        input_ids      = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        metrics        = batch['base_metrics'].to(device)
        scores         = batch['base_score'].to(device)

        logits_metrics = model(input_ids=input_ids, attention_mask=attention_mask)

        for i, logit_metric in enumerate(logits_metrics):
            _, preds = torch.max(logit_metric, dim=1)
            pred_metrics.append(preds.cpu().tolist())

        pred_scores = []
        # for j in range(len(logit_metric)):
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
            pred_scores.append(pred_cvss.scores()[0])

        pred_scores = torch.tensor(pred_scores, dtype=torch.float32).to(device)

        # Monitoring only (non-differentiable)
        criterion = nn.L1Loss()
        loss_scores = criterion(pred_scores, scores)

        loss_metrics = 0
        for i, logit_metric in enumerate(logits_metrics):
            criterion = nn.CrossEntropyLoss(weight=metrics_weights[i], label_smoothing=label_smooth)
            loss_metrics += criterion(logit_metric, metrics[:, i])

        loss_metrics.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss         += loss_metrics.item() + loss_scores.item()
        total_loss_scores  += loss_scores.item()
        total_loss_metrics += loss_metrics.item()

    train_loss         = total_loss         / len(data_loader)
    train_score_loss   = total_loss_scores  / len(data_loader)
    train_metrics_loss = total_loss_metrics / len(data_loader)

    return train_loss, train_score_loss, train_metrics_loss




#######################
# EVALUATION FUNCTION #
#######################

def eval_loop(model, data_loader, device):
    model.eval()

    total_loss         = 0
    total_loss_scores  = 0
    total_loss_metrics = 0

    pred_severities = []
    real_severities = []

    all_pred_metrics = {name: [] for name in metric_names}
    all_real_metrics = {name: [] for name in metric_names}

    with torch.no_grad():
        for batch in data_loader:

            pred_metrics = []

            input_ids       = batch['input_ids'].to(device)
            attention_mask  = batch['attention_mask'].to(device)
            metrics         = batch['base_metrics'].to(device)
            scores          = batch['base_score'].to(device)
            base_severities = batch['base_severity'].to(device)

            logits_metrics = model(input_ids=input_ids, attention_mask=attention_mask)

            for i, logit_metric in enumerate(logits_metrics):
                _, preds = torch.max(logit_metric, dim=1)
                pred_metrics.append(preds.cpu().tolist())

            for i, name in enumerate(metric_names):
                all_pred_metrics[name].extend(pred_metrics[i])
                all_real_metrics[name].extend(metrics[:, i].cpu().tolist())

            pred_scores = []
            batch_severities = []
            # for j in range(len(logit_metric)):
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
                pred_scores.append(pred_cvss.scores()[0])
                batch_severities.append(pred_cvss.severities()[0].upper())

            real_severities.extend(base_severities.cpu().tolist())
            pred_severities.extend(map_strings_to_numbers(batch_severities, baseSeverity))

            pred_scores = torch.tensor(pred_scores, dtype=torch.float32).to(device)

            criterion = nn.L1Loss()
            loss_scores = criterion(pred_scores, scores)

            loss_metrics = 0
            for i, logit_metric in enumerate(logits_metrics):
                criterion = nn.CrossEntropyLoss()
                loss_metrics += criterion(logit_metric, metrics[:, i])

            total_loss         += loss_metrics.item() + loss_scores.item()
            total_loss_scores  += loss_scores.item()
            total_loss_metrics += loss_metrics.item()

        valid_loss         = total_loss         / len(data_loader)
        valid_score_loss   = total_loss_scores  / len(data_loader)
        valid_metrics_loss = total_loss_metrics / len(data_loader)

        acc_score = accuracy_score(real_severities, pred_severities)

        class_report = classification_report(real_severities, pred_severities,
                                             labels=[1, 2, 3, 4], target_names=baseSeverity[1:],
                                             zero_division=0, output_dict=True)

        conf_mat = confusion_matrix(real_severities, pred_severities, labels=list(range(len(baseSeverity))))

        per_metric_reports = {}
        for name in metric_names:
            labels_list = metric_label_maps[name]
            per_metric_reports[name] = classification_report(
                all_real_metrics[name], all_pred_metrics[name],
                labels=list(range(len(labels_list))), target_names=labels_list,
                zero_division=0, output_dict=True)

        return valid_loss, valid_score_loss, valid_metrics_loss, acc_score, class_report, conf_mat, per_metric_reports




####################
# PREDICT FUNCTION #
####################

def predict(description, model, tokenizer, max_length, device):
    cvss = []
    model.eval()

    encoding = tokenizer(description, return_tensors='pt', max_length=max_length, padding='max_length', truncation=True)
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        logits_metrics = model(input_ids=input_ids, attention_mask=attention_mask)

    for i, logit_metric in enumerate(logits_metrics):
        _, preds = torch.max(logit_metric, dim=1)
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
#    new_test_descriptions.append(desc + "\n" + patch_log[:PATCH_LOG_MAX_CHARS])

train_descriptions = new_train_descriptions
valid_descriptions = new_valid_descriptions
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




######################
# MODEL'S PARAMETERS #
######################

max_length = 512
batch_size = 16
num_epochs = 20

bert_model_name = 'bert-base-uncased'
learning_rate = 2e-5
weight_decay  = 1e-2
dropout_rate  = 1e-1
label_smoothing = 1e-1

patience=5
delta=1e-4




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




##################
# METRIC WEIGHTS #
##################

# - 'NONE': Uniform weights (1.0 for all classes)
# - 'INS': Inverse of Number of Samples (1 / N)
# - 'SNS': Square Root of Number of Samples (sqrt(N))
# - 'ISNS': Inverse Square Root of Number of Samples (1 / sqrt(N))
# - 'ENS': Effective Number of Samples (Class-Balanced Loss, Cui et al.)

method = "NONE"
beta = 0.999

metrics_weights = compute_metric_class_weights(train_dataset, method, beta, device)

print(f"Normalized {method} metrics_weights:")
for mw in metrics_weights:
    print(mw)




##################
# MODEL CREATION #
##################

model = BERTMultiTaskClassifier(bert_model_name, cve_output_sizes, dropout_rate).to(device)

# Resize token embeddings to accommodate new CWE special tokens
model.bert.resize_token_embeddings(len(tokenizer))

early_stopping = EarlyStopping(patience, delta, maximization=True)




#########################################
# OPTIMIZER AND LEARNING RATE SCHEDULER #
#########################################

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
total_steps = len(train_dataloader) * num_epochs
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)




##########################
# TRAIN & EVALUATE MODEL #
##########################

train_losses = []
train_score_losses = []
train_metrics_losses = []

valid_losses = []
valid_score_losses = []
valid_metrics_losses = []

valid_accuracies = []
conf_matrices = []
reports = []
metric_reports_list = []

start_time = time.perf_counter()

for epoch in range(num_epochs):
    print(f"EPOCH {epoch + 1}/{num_epochs}")

    train_loss, train_score_loss, train_metrics_loss = train_loop(model, train_dataloader, optimizer, scheduler, metrics_weights, label_smoothing, device)
    print(f"TRAIN LOSS: {train_loss:.4f}, SCORE LOSS: {train_score_loss:.4f}, METRICS LOSS: {train_metrics_loss:.4f}")

    train_losses.append(train_loss)
    train_score_losses.append(train_score_loss)
    train_metrics_losses.append(train_metrics_loss)

    valid_loss, valid_score_loss, valid_metrics_loss, accuracy, report, conf_matrix, per_metric_report = eval_loop(model, valid_dataloader, device)
    print(f"VALID LOSS: {valid_loss:.4f}, SCORE LOSS: {valid_score_loss:.4f}, METRICS LOSS: {valid_metrics_loss:.4f}")
    print(f"VALID ACCURACY: {accuracy:.4f}")
    print(format_classification_report(report, digits=4))
    print()

    valid_losses.append(valid_loss)
    valid_score_losses.append(valid_score_loss)
    valid_metrics_losses.append(valid_metrics_loss)

    valid_accuracies.append(accuracy)
    conf_matrices.append(conf_matrix)
    reports.append(report)
    metric_reports_list.append(per_metric_report)

    early_stopping(report['macro avg']['f1-score'], epoch, model)
    if early_stopping.early_stop:
        print(f"Early stopping - overfitting identified - saving best epoch: {early_stopping.best_epoch + 1}")
        break

end_time = time.perf_counter()

trained_epochs = (epoch + 1)

elapsed_time_seconds = end_time - start_time
mins, secs = divmod(elapsed_time_seconds, 60)
hours, mins = divmod(mins, 60)

print(f"TRAINING TIME ON ({device}): {int(hours):02}h:{int(mins):02}m:{int(secs):02}s on {trained_epochs} epochs")

torch.save(early_stopping.best_model_state, "models/bert_multihead-COMBINED_4-cws_SNS-aug_8-cwes-patches.model")




##############
# DATA PLOTS #
##############

# Plot training curves
plot_loss_curves(train_losses, train_score_losses, train_metrics_losses, graph_label="Training", position="upper right", epochs=None)

# Plot validation curves
plot_loss_curves(valid_losses, valid_score_losses, valid_metrics_losses, graph_label="Validation", position="center right", epochs=None)

# Plot evaluation curve
plot_accuracy_curve(valid_accuracies, position="center right")

# Plot bar graph curve
plot_classification_report_bar_charts(reports[early_stopping.best_epoch], baseSeverity[1:], "Base Severity", position="upper right")

plot_confusion_matrix_heatmap(conf_matrices[early_stopping.best_epoch], baseSeverity, reverse_order=False)

print(f"BEST EPOCH: {early_stopping.best_epoch+1}")
print()
print(f"TRAIN LOSS: {train_losses[early_stopping.best_epoch]:.4f}, SCORE LOSS: {train_score_losses[early_stopping.best_epoch]:.4f}, METRICS LOSS: {train_metrics_losses[early_stopping.best_epoch]:.4f}")
print(f"VALID LOSS: {valid_losses[early_stopping.best_epoch]:.4f}, SCORE LOSS: {valid_score_losses[early_stopping.best_epoch]:.4f}, METRICS LOSS: {valid_metrics_losses[early_stopping.best_epoch]:.4f}")
print(f"VALID ACCURACY: {valid_accuracies[early_stopping.best_epoch]:.4f}")
print(f"MACRO F1-SCORE: {reports[early_stopping.best_epoch].get('macro avg', {}).get('f1-score', {}):.4f}")
print()
print(format_classification_report(reports[early_stopping.best_epoch], digits=4))




############################
# PER-METRIC LATEX RESULTS #
############################

print()
print("=" * 80)
print("LATEX TABLE: SEVERITY RESULTS")
print("=" * 80)
print(format_severity_latex_table(reports[early_stopping.best_epoch], digits=4))
print()
print("=" * 80)
print("LATEX TABLE: PER-METRIC RESULTS")
print("=" * 80)
print(format_per_metric_latex_table(metric_reports_list[early_stopping.best_epoch], digits=4))




#####################
## TEST PREDICTION ##
#####################

for test_id, test_metric, test_description in zip(test_ids, test_metrics, test_descriptions):

    pred_cvss, pred_score, pred_severity, pred_string = predict(test_description, model, tokenizer, max_length, device)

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

