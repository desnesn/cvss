#!/usr/bin/env python
# coding: utf-8

# In[1]:


#############
# LIBRARIES #
#############

import ollama
import pickle
import nvdlib
import os
import re
import subprocess
import time

from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from pathlib import Path
from tqdm import tqdm
from typing import List, Tuple

from helper_library import baseSeverity
from helper_library import attackVector
from helper_library import attackComplexity
from helper_library import privilegesRequired
from helper_library import userInteraction
from helper_library import scope
from helper_library import confidentialityImpact
from helper_library import integrityImpact
from helper_library import availabilityImpact

from helper_library import map_strings_to_numbers


# In[2]:


###################
# INCLUDE HELPERS #
###################

get_ipython().run_line_magic('run', 'helper_library.py')


# In[3]:


#########
# SETUP #
#########

print("Installing nvdlib ... ", end="")
os.system("!pip3 install -q nvdlib 2> /dev/null")
print("done")

print("Installing cvss ... ", end="")
os.system("!pip3 install -q cvss 2> /dev/null")
print("done")


# In[4]:


######################
# CVE DATA FUNCTIONS #
######################

def generate_date_chunks(start_year, end_date):
    """Generates 120-day windows from start_year to end_date."""
    current_start = datetime(start_year, 1, 1, 0, 0)

    while current_start < end_date:
        # NIST limit is 120 days; we use 119 to be safe
        current_end = current_start + timedelta(days=119, hours=23, minutes=59)

        # Don't search into the future
        if current_end > end_date:
            current_end = end_date

        yield (
            current_start.strftime('%Y-%m-%d %H:%M'),
            current_end.strftime('%Y-%m-%d %H:%M')
        )

        # Start 1 minute after the current end to avoid overlap/gaps
        current_start = current_end + timedelta(minutes=1)


def fetch_all_kernel_cves(api_key=None):
    all_cves = []
    start_year = 1999
    now = datetime.now()

    print(f"#################")
    print(f"## CVE crawler ##")
    print(f"#################")
    print(f"\nOnly 120 window searches are allowed by NVD\n")

    # Iterate through the generated 120-day windows
    for start, end in generate_date_chunks(start_year, now):
        print(f"{start} to {end} ... ", end='')

        try:
            # We use the CPE for the kernel to keep results relevant
            results = nvdlib.searchCVE(
                pubStartDate=start,
                pubEndDate=end,
                virtualMatchString='cpe:2.3:o:linux:linux_kernel',
                key=api_key,
                delay=6 if not api_key else 0.6
            )
            all_cves.extend(results)
            print(f"{len(results)} Linux kernel CVEs")

        except Exception as e:
            print(f"  > Error in window {start}-{end}: {e}")
            # Optional: add a retry logic or skip
            continue

    return all_cves


def filter_cvssv31(cve_list):
  cvssv31_cves = []

  for cve in cve_list:
      # Check if v31score attribute exists and is not None
      # nvdlib usually assigns None or raises an AttributeError if it's missing
      if hasattr(cve, 'v31score') and cve.v31score is not None:
          cvssv31_cves.append(cve)

  return cvssv31_cves


def filter_patched_cvss31(cvssv31_list: List) -> Tuple[List, List]:
    patched_kernel_cves = []
    cve_patches = []

    for cve in cvssv31_list:
        has_patch = False

        for ref in getattr(cve, 'references', []):
            url = ref.url.lower()

            repo_dir = None
            if "git.kernel.org/stable" in url:
                repo_dir = "/home/ai/linux_stable"
            elif "torvalds/linux.git" in url:
                repo_dir = "/home/ai/linux"

            if repo_dir:
                match = re.search(r'(?:id=|commit/|/c/)([a-f0-9]{7,40})', url)

                if match:
                    commit_id = match.group(1)

                    try:
                        # Use subprocess to run git in the appropriate directory
                        result = subprocess.run(
                            ["git", "log", "-1", "--format=%B", commit_id],
                            cwd=repo_dir,
                            capture_output=True,
                            text=True,
                            check=True
                        )

                        cve_patches.append({
                            'cve_id': getattr(cve, 'id', 'Unknown_CVE'),
                            'commit_id': commit_id,
                            'patch_log': result.stdout.strip()
                        })

                        # Set has_patch to True ONLY if git successfully found the commit
                        has_patch = True 

                    except subprocess.CalledProcessError:
                        # Silently skip bad objects/commits missing from the local tree
                        continue 

                    except FileNotFoundError:
                        print(f"Error: Directory {repo_dir} does not exist.")

                    # We found a valid patch and fetched it successfully, no need to check other references
                    break

        if has_patch:
            patched_kernel_cves.append(cve)

    return patched_kernel_cves, cve_patches


# Reads cve pre-processed dataset
def load_cve_data(patched_cvssv31_cves, cve_patches):

    patch_logs = []

    ids          = [cve.id for cve in patched_cvssv31_cves]
    metrics      = [cve.metrics.cvssMetricV31[0].cvssData for cve in patched_cvssv31_cves if hasattr(cve, 'metrics') and cve.metrics.cvssMetricV31]
    descriptions = [desc.value for cve in patched_cvssv31_cves if hasattr(cve, 'descriptions') for desc in cve.descriptions if desc.lang == 'en']
    dirty_patch_logs = [entry['patch_log'] for entry in cve_patches]

    # Regex pattern to match standard email addresses
    email_pattern = re.compile(r'[\w\.-]+@[\w\.-]+')

    # Common git patch metadata prefixes (using lowercase for case-insensitive matching)
    git_trailers = (
        "signed-off-by:",
        "tested-by:",
        "cc:",
        "to:",
        "reviewed-by:",
        "acked-by:",
        "reported-by:",
        "suggested-by:",
        "co-developed-by:"
    )

    for log in dirty_patch_logs:
        cleaned_lines = []

        # Process each line in the multiline log text
        for line in log.split('\n'):
            line_lower = line.strip().lower()

            # Skip the line if it starts with a known git trailer
            if line_lower.startswith(git_trailers):
                continue

            # Skip the line if it contains an email address
            if email_pattern.search(line):
                continue

            # If it passes the checks, keep the line
            cleaned_lines.append(line)

        # Reassemble the cleaned lines back into a single multiline string
        new_string = '\n'.join(cleaned_lines).strip()

        # Also clear information that might not help classification such as
        # Links and stack traces, just like the CVE descriptions get cleaned
        clean_patch_log = clean_cve_text(new_string)
        patch_logs.append(clean_patch_log)

    return ids, metrics, descriptions, patch_logs


# In[5]:


#####################
# DATASET FUNCTIONS #
#####################

# Fetches 4 samples of each severity and remove it from dataset
def create_test_dataset(ids, metrics, descriptions, patch_logs):

    test_ids = []
    test_metrics = []
    test_descriptions = []
    test_patch_logs = []

    # Dictionary to store the first index found for each
    first_indices = {}

    for i, metric in enumerate(metrics):
        severity = metric.baseSeverity

        # If the severity is one we want AND we haven't recorded it yet
        if severity in baseSeverity and severity not in first_indices:
            first_indices[severity] = i

        # Optional: Stop early if we have found all four to save time
        if len(first_indices) == len(baseSeverity):
            break

    # Add invididual samples to test dataset
    for sev, idx in first_indices.items():
        test_ids.append(ids[idx])
        test_metrics.append(metrics[idx])
        test_descriptions.append(descriptions[idx])
        test_patch_logs.append(patch_logs[idx])

    # Remove samples from dataset
    for sev, idx in reversed(first_indices.items()):
        ids.pop(idx)
        metrics.pop(idx)
        descriptions.pop(idx)
        patch_logs.pop(idx)

    return test_ids, test_metrics, test_descriptions, test_patch_logs


# In[6]:


################
# DATA AUGMENT #
################

def augment_cve_dataset(ids, metrics, descriptions, patch_logs, llm, samples, dataset_name):

    new_ids = []
    new_metrics = []
    new_descriptions = []
    new_patch_logs = []

    print(f"AUGMENTATION OF {dataset_name}")
    for id, metric, desc, patch_log in tqdm(zip(ids, metrics, descriptions, patch_logs), total=len(ids)):
        if (metric.baseSeverity == 'LOW') or (metric.baseSeverity == 'CRITICAL'):

            if (samples == 1):
                pr = (f"Consider the following CVE description for the Linux Kernel:\n{desc}\n"
                      f"Rewrite {samples} new sample with the same technical meaning, while also avoiding changing kernel and security "
                      f"keyworks from the description. Use only a '<|CVE_SAMPLE_SEPARATOR|>' separator at the end "
                      f"(do not enumerate, nor break a line), so I can parse your output into a string")
            else:
                pr = (f"Consider the following CVE description for the Linux Kernel:\n{desc}\n"
                      f"Rewrite {samples} new samples with the same technical meaning, while also avoiding changing kernel and security "
                      f"keyworks from the description. Use only a '<|CVE_SAMPLE_SEPARATOR|>' separator at the end "
                      f"of each sample (do not enumerate, nor break a line), so I can parse your output into a "
                      f"vector of {samples} size")

            result = ollama.generate(model=llm, prompt=pr)

            # Split and filter out empty strings
            new_samples = [s.strip() for s in result['response'].split("<|CVE_SAMPLE_SEPARATOR|>") if s.strip()]

            for sample in new_samples:
                new_ids.append(id)
                new_metrics.append(metric)
                new_descriptions.append(sample)
                new_patch_logs.append(patch_log)

    return new_ids, new_metrics, new_descriptions, new_patch_logs


# In[7]:


#########
# TESTS #
#########

# low = 0
# samples = 5

# print("AUGMENTATION")

# for id, metric, desc in tqdm(zip(ids, metrics, descriptions), total=len(ids)):

#     if(metric.baseSeverity == 'LOW') or (metric.baseSeverity == 'CRITICAL'):
#         #print(desc)
#         #print()
#         pr = f"Consider the following CVE description for the Linux Kernel:\n{desc}\nRewrite {samples} \
#                new samples with the same technical meaning, while also avoiding changing kernel and security \
#                keyworks from the description. Use only a '<|CVE_SAMPLE_SEPARATOR|>' separator (do not enumerate, \
#                nor break a line), so I can parse your output into a vector of {samples}"

#         result = ollama.generate(model, prompt=pr)

#         # print(type(result['response']))
#         # print(result['response'])

#         new_samples = result['response'].split("<|CVE_SAMPLE_SEPARATOR|>")
#         #new_samples = [s.strip() for s in samples if s.strip()]

#         # for i, sample in enumerate(new_samples):
#         #     print(f"{i}: {sample}")

#         low=low+1

#     if(low==5):
#         break

# pr = f"Tell me a joke in C language"
# result = ollama.generate(model=llm, prompt=pr)
# print(result)


# In[8]:


# --- Execution ---
# PRO TIP: Without an API key, this will take ~10-15 minutes due to the 6s sleep.
# Get one at https://nvd.nist.gov/developers/request-an-api-key
MY_API_KEY = 'MY_API_KEY'


# In[9]:


# SAVE ON GOOGLE DRIVE #

# drive.mount('/content/drive')

# # Specify the file path within your Google Drive
# file_path = '/content/drive/MyDrive/doc_usp/thesis_code/cves.dataset'

# # Open the file in write mode ('w') and write content
# with open(file_path, 'wb') as file:
#     pickle.dump(all_cves, file)


# In[10]:


###################
# DATE AND FOLDER #
###################

date_str = "2026-10-14"

folder_path = Path(f"{date_str}")
folder_path.mkdir(parents=True, exist_ok=True)


# In[11]:


################
# DATA CRAWLER #
################

filename = f"{date_str}/all_cves_{date_str}.data"
all_cves = fetch_all_kernel_cves(MY_API_KEY)

print(f"CVE crawler complete!")
print("-" * 30)
print(f"Total Linux Kernel CVEs found (1999-Today): {len(all_cves)}")

with open(filename, 'wb') as file:
    pickle.dump(all_cves, file)
    print(f"Full dataset saved on file: {filename} dataset")


# In[12]:


#################
# LOAD ALL CVEs #
#################

with open(f"{date_str}/all_cves_{date_str}.data", 'rb') as file:
    all_cves = pickle.load(file)

##################
# CVSSv31 FILTER #
##################

cvssv31_cves = filter_cvssv31(all_cves)
patched_cvssv31_cves, cve_patches = filter_patched_cvss31(cvssv31_cves)

print(f"Amount of all CVEs: {len(all_cves)}")
print(f"Amount of CVSSv3.1 CVEs: {len(cvssv31_cves)}")
print(f"Amount of patched CVSSv3.1 CVEs: {len(patched_cvssv31_cves)}")
print(f"Amount of patches cve_patches: {len(cve_patches)}")
print()

# 1. Assert lengths match exactly
assert len(patched_cvssv31_cves) == len(cve_patches), "Error: The lengths of the two lists do not match."

if patched_cvssv31_cves:
    total_len = len(patched_cvssv31_cves)

    first_idx = 0
    middle_idx = total_len // 2
    last_idx = -1

    # 2. Assert first, middle, and last CVE IDs align properly between lists
    assert getattr(patched_cvssv31_cves[first_idx], 'id') == cve_patches[first_idx]['cve_id'], \
        f"First item mismatch: {getattr(patched_cvssv31_cves[first_idx], 'id')} != {cve_patches[first_idx]['cve_id']}"

    assert getattr(patched_cvssv31_cves[middle_idx], 'id') == cve_patches[middle_idx]['cve_id'], \
        f"Middle item mismatch: {getattr(patched_cvssv31_cves[middle_idx], 'id')} != {cve_patches[middle_idx]['cve_id']}"

    assert getattr(patched_cvssv31_cves[last_idx], 'id') == cve_patches[last_idx]['cve_id'], \
        f"Last item mismatch: {getattr(patched_cvssv31_cves[last_idx], 'id')} != {cve_patches[last_idx]['cve_id']}"

    print("All assertions passed: Lists are aligned and bad commits were successfully filtered out.")

#######################################
# SAVE CVSS31 and CVSS31_PATCHED CVES #
#######################################

cvss31_filename = f"{date_str}/cvssv31_cves_{date_str}.data"
with open(cvss31_filename, 'wb') as file:
    pickle.dump(cvssv31_cves, file)

patched_cvssv31_cves_filename = f"{date_str}/patched_cvssv31_cves_{date_str}.data"
with open(patched_cvssv31_cves_filename, 'wb') as file:
    pickle.dump(patched_cvssv31_cves, file)

patched_cvssv31_cves_patches_filename = f"{date_str}/patched_cvssv31_cves_{date_str}_patches.data"
with open(patched_cvssv31_cves_patches_filename, 'wb') as file:
    pickle.dump(cve_patches, file)


# In[13]:


# print(patched_cvssv31_cves[0])
# print()
# print(cve_patches[0])
# print(cve_patches[0]['patch_log'])


# In[14]:


####################
# PRE-PROCESS DATA #
####################

ids, metrics, descriptions, patch_logs = load_cve_data(patched_cvssv31_cves, cve_patches)

test_ids, test_metrics, test_descriptions, test_patch_logs = create_test_dataset(ids, metrics, descriptions, patch_logs)


# In[15]:


#########
# TESTS #
#########

# print(patched_cvssv31_cves[1])
# print()
#print(cve_patches[3])
# print()
# print(test_ids[3])
# print(test_patch_logs[3])

# print(ids[0])
# print(metrics[0].availabilityImpact)
# print(metrics[0].baseScore)
# print(metrics[0])
# print(descriptions[0])
# print()
# print(len(ids))
# print(len(metrics))
# print(len(descriptions))

#a=extract_subitem_vector(metrics, 'attackVector')
#metrics[0].attackVector
# ids          = [cve.id for cve in patched_cvssv31_cves]
#     # [cve.metrics.cvssMetricV31 for cve in patched_cvssv31_cves]
#     metrics      = [cve.metrics.cvssMetricV31[0].cvssData for cve in patched_cvssv31_cves if hasattr(cve, 'metrics') and cve.metrics.cvssMetricV31]
#     descriptions = [desc.value for cve in patched_cvssv31_cves if hasattr(cve, 'descriptions') for desc in cve.descriptions if desc.lang == 'en']

#a = [metric.attackVector for metric in metrics]
#print(a)
#print(metrics[4].attackVector)


# In[16]:


##############
# DATA SPLIT #
##############

train_ids,          valid_ids,          \
train_metrics,      valid_metrics,      \
train_descriptions, valid_descriptions, \
train_patch_logs,   valid_patch_logs    = train_test_split(ids, metrics, descriptions, patch_logs, test_size=0.3, random_state=42)


# In[17]:


###############
# SAVING DATA #
###############

#########
# TRAIN #
#########

with open(f"{date_str}/train_ids_{date_str}.data", 'wb') as file:
    pickle.dump(train_ids, file)

with open(f"{date_str}/train_metrics_{date_str}.data", 'wb') as file:
    pickle.dump(train_metrics, file)

with open(f"{date_str}/train_descriptions_{date_str}.data", 'wb') as file:
    pickle.dump(train_descriptions, file)

with open(f"{date_str}/train_patch_logs_{date_str}.data", 'wb') as file:
    pickle.dump(train_patch_logs, file)

#########
# VALID #
#########

with open(f"{date_str}/valid_ids_{date_str}.data", 'wb') as file:
    pickle.dump(valid_ids, file)

with open(f"{date_str}/valid_metrics_{date_str}.data", 'wb') as file:
    pickle.dump(valid_metrics, file)

with open(f"{date_str}/valid_descriptions_{date_str}.data", 'wb') as file:
    pickle.dump(valid_descriptions, file)

with open(f"{date_str}/valid_patch_logs_{date_str}.data", 'wb') as file:
    pickle.dump(valid_patch_logs, file)

#########
# TESTS #
#########

with open(f"{date_str}/test_ids_{date_str}.data", 'wb') as file:
    pickle.dump(test_ids, file)

with open(f"{date_str}/test_metrics_{date_str}.data", 'wb') as file:
    pickle.dump(test_metrics, file)

with open(f"{date_str}/test_descriptions_{date_str}.data", 'wb') as file:
    pickle.dump(test_descriptions, file)

with open(f"{date_str}/test_patch_logs_{date_str}.data", 'wb') as file:
    pickle.dump(test_patch_logs, file)


# In[18]:


################
# DATA AUGMENT #
################

# llm='gemma4'
llm="gemma4:31b"


# In[19]:


##################
# 1 EXTRA SAMPLE #
##################

print(f"AUGMENTING LOW AND CRITICAL SAMPLES BY 1 SAMPLE")

train_ids_aug_1, train_metrics_aug_1, train_descriptions_aug_1, train_patch_logs_aug_1 = augment_cve_dataset(train_ids, train_metrics, train_descriptions, train_patch_logs, llm, 1, "TRAINING")
valid_ids_aug_1, valid_metrics_aug_1, valid_descriptions_aug_1, valid_patch_logs_aug_1 = augment_cve_dataset(valid_ids, valid_metrics, valid_descriptions, valid_patch_logs, llm, 1, "VALIDATION")

print()

# TRAIN SAMPLES #

with open(f"{date_str}/train_ids_aug_1_{date_str}.data", 'wb') as file:
    pickle.dump(train_ids_aug_1, file)

with open(f"{date_str}/train_metrics_aug_1_{date_str}.data", 'wb') as file:
    pickle.dump(train_metrics_aug_1, file)

with open(f"{date_str}/train_descriptions_aug_1_{date_str}.data", 'wb') as file:
    pickle.dump(train_descriptions_aug_1, file)

with open(f"{date_str}/train_patch_logs_aug_1_{date_str}.data", 'wb') as file:
    pickle.dump(train_patch_logs_aug_1, file)

# VALID SAMPLES #

with open(f"{date_str}/valid_ids_aug_1_{date_str}.data", 'wb') as file:
    pickle.dump(valid_ids_aug_1, file)

with open(f"{date_str}/valid_metrics_aug_1_{date_str}.data", 'wb') as file:
    pickle.dump(valid_metrics_aug_1, file)

with open(f"{date_str}/valid_descriptions_aug_1_{date_str}.data", 'wb') as file:
    pickle.dump(valid_descriptions_aug_1, file)

with open(f"{date_str}/valid_patch_logs_aug_1_{date_str}.data", 'wb') as file:
    pickle.dump(valid_patch_logs_aug_1, file)


# In[20]:


###################
# 2 EXTRA SAMPLES #
###################

print(f"AUGMENTING LOW AND CRITICAL SAMPLES BY 2 SAMPLES")

train_ids_aug_2, train_metrics_aug_2, train_descriptions_aug_2, train_patch_logs_aug_2 = augment_cve_dataset(train_ids, train_metrics, train_descriptions, train_patch_logs, llm, 2, "TRAINING")
valid_ids_aug_2, valid_metrics_aug_2, valid_descriptions_aug_2, valid_patch_logs_aug_2 = augment_cve_dataset(valid_ids, valid_metrics, valid_descriptions, valid_patch_logs, llm, 2, "VALIDATION")

print()

# TRAIN SAMPLES #

with open(f"{date_str}/train_ids_aug_2_{date_str}.data", 'wb') as file:
    pickle.dump(train_ids_aug_2, file)

with open(f"{date_str}/train_metrics_aug_2_{date_str}.data", 'wb') as file:
    pickle.dump(train_metrics_aug_2, file)

with open(f"{date_str}/train_descriptions_aug_2_{date_str}.data", 'wb') as file:
    pickle.dump(train_descriptions_aug_2, file)

with open(f"{date_str}/train_patch_logs_aug_2_{date_str}.data", 'wb') as file:
    pickle.dump(train_patch_logs_aug_2, file)

# VALID SAMPLES #

with open(f"{date_str}/valid_ids_aug_2_{date_str}.data", 'wb') as file:
    pickle.dump(valid_ids_aug_2, file)

with open(f"{date_str}/valid_metrics_aug_2_{date_str}.data", 'wb') as file:
    pickle.dump(valid_metrics_aug_2, file)

with open(f"{date_str}/valid_descriptions_aug_2_{date_str}.data", 'wb') as file:
    pickle.dump(valid_descriptions_aug_2, file)

with open(f"{date_str}/valid_patch_logs_aug_2_{date_str}.data", 'wb') as file:
    pickle.dump(valid_patch_logs_aug_2, file)


# In[21]:


###################
# 3 EXTRA SAMPLES #
###################

print(f"AUGMENTING LOW AND CRITICAL SAMPLES BY 3 SAMPLES")

train_ids_aug_3, train_metrics_aug_3, train_descriptions_aug_3, train_patch_logs_aug_3 = augment_cve_dataset(train_ids, train_metrics, train_descriptions, train_patch_logs, llm, 3, "TRAINING")
valid_ids_aug_3, valid_metrics_aug_3, valid_descriptions_aug_3, valid_patch_logs_aug_3 = augment_cve_dataset(valid_ids, valid_metrics, valid_descriptions, valid_patch_logs, llm, 3, "VALIDATION")

print()

# TRAIN SAMPLES #

with open(f"{date_str}/train_ids_aug_3_{date_str}.data", 'wb') as file:
    pickle.dump(train_ids_aug_3, file)

with open(f"{date_str}/train_metrics_aug_3_{date_str}.data", 'wb') as file:
    pickle.dump(train_metrics_aug_3, file)

with open(f"{date_str}/train_descriptions_aug_3_{date_str}.data", 'wb') as file:
    pickle.dump(train_descriptions_aug_3, file)

with open(f"{date_str}/train_patch_logs_aug_3_{date_str}.data", 'wb') as file:
    pickle.dump(train_patch_logs_aug_3, file)

# VALID SAMPLES #

with open(f"{date_str}/valid_ids_aug_3_{date_str}.data", 'wb') as file:
    pickle.dump(valid_ids_aug_3, file)

with open(f"{date_str}/valid_metrics_aug_3_{date_str}.data", 'wb') as file:
    pickle.dump(valid_metrics_aug_3, file)

with open(f"{date_str}/valid_descriptions_aug_3_{date_str}.data", 'wb') as file:
    pickle.dump(valid_descriptions_aug_3, file)

with open(f"{date_str}/valid_patch_logs_aug_3_{date_str}.data", 'wb') as file:
    pickle.dump(valid_patch_logs_aug_3, file)


# In[22]:


###################
# 5 EXTRA SAMPLES #
###################

print(f"AUGMENTING LOW AND CRITICAL SAMPLES BY 5 SAMPLES")

train_ids_aug_5, train_metrics_aug_5, train_descriptions_aug_5, train_patch_logs_aug_5 = augment_cve_dataset(train_ids, train_metrics, train_descriptions, train_patch_logs, llm, 5, "TRAINING")
valid_ids_aug_5, valid_metrics_aug_5, valid_descriptions_aug_5, valid_patch_logs_aug_5 = augment_cve_dataset(valid_ids, valid_metrics, valid_descriptions, valid_patch_logs, llm, 5, "VALIDATION")

print()

# TRAIN SAMPLES #

with open(f"{date_str}/train_ids_aug_5_{date_str}.data", 'wb') as file:
    pickle.dump(train_ids_aug_5, file)

with open(f"{date_str}/train_metrics_aug_5_{date_str}.data", 'wb') as file:
    pickle.dump(train_metrics_aug_5, file)

with open(f"{date_str}/train_descriptions_aug_5_{date_str}.data", 'wb') as file:
    pickle.dump(train_descriptions_aug_5, file)

with open(f"{date_str}/train_patch_logs_aug_5_{date_str}.data", 'wb') as file:
    pickle.dump(train_patch_logs_aug_5, file)

# VALID SAMPLES #

with open(f"{date_str}/valid_ids_aug_5_{date_str}.data", 'wb') as file:
    pickle.dump(valid_ids_aug_5, file)

with open(f"{date_str}/valid_metrics_aug_5_{date_str}.data", 'wb') as file:
    pickle.dump(valid_metrics_aug_5, file)

with open(f"{date_str}/valid_descriptions_aug_5_{date_str}.data", 'wb') as file:
    pickle.dump(valid_descriptions_aug_5, file)

with open(f"{date_str}/valid_patch_logs_aug_5_{date_str}.data", 'wb') as file:
    pickle.dump(valid_patch_logs_aug_5, file)


# In[23]:


###################
# 8 EXTRA SAMPLES #
###################

print(f"AUGMENTING LOW AND CRITICAL SAMPLES BY 8 SAMPLES")

train_ids_aug_8, train_metrics_aug_8, train_descriptions_aug_8, train_patch_logs_aug_8 = augment_cve_dataset(train_ids, train_metrics, train_descriptions, train_patch_logs, llm, 8, "TRAINING")
valid_ids_aug_8, valid_metrics_aug_8, valid_descriptions_aug_8, valid_patch_logs_aug_8 = augment_cve_dataset(valid_ids, valid_metrics, valid_descriptions, valid_patch_logs, llm, 8, "VALIDATION")

print()

# TRAIN SAMPLES #

with open(f"{date_str}/train_ids_aug_8_{date_str}.data", 'wb') as file:
    pickle.dump(train_ids_aug_8, file)

with open(f"{date_str}/train_metrics_aug_8_{date_str}.data", 'wb') as file:
    pickle.dump(train_metrics_aug_8, file)

with open(f"{date_str}/train_descriptions_aug_8_{date_str}.data", 'wb') as file:
    pickle.dump(train_descriptions_aug_8, file)

with open(f"{date_str}/train_patch_logs_aug_8_{date_str}.data", 'wb') as file:
    pickle.dump(train_patch_logs_aug_8, file)

# VALID SAMPLES #

with open(f"{date_str}/valid_ids_aug_8_{date_str}.data", 'wb') as file:
    pickle.dump(valid_ids_aug_8, file)

with open(f"{date_str}/valid_metrics_aug_8_{date_str}.data", 'wb') as file:
    pickle.dump(valid_metrics_aug_8, file)

with open(f"{date_str}/valid_descriptions_aug_8_{date_str}.data", 'wb') as file:
    pickle.dump(valid_descriptions_aug_8, file)

with open(f"{date_str}/valid_patch_logs_aug_8_{date_str}.data", 'wb') as file:
    pickle.dump(valid_patch_logs_aug_8, file)


# **THE END**

# In[24]:


############
# CVE LOAD #
############

# # ids, metrics, descriptions = load_cve_data(all_cves)
# ids, metrics, descriptions = load_cve_data(patched_cvssv31_cves)
# sevs = [metric.baseSeverity for metric in metrics]
# sev_counts = Counter(sevs)

# # sevs[0]
# print(sev_counts)


# In[25]:


################
# NVDLIB TESTS #
################

# r = nvdlib.searchCVE(cveId='CVE-2024-53203')[0]
# # print(r.v31severity + ' - ' + str(r.v31score))
# # print(r.descriptions[0].value)
# # print(r.v31vector)
# # r

# # for i in r.weaknesses:
# #   print(i)

# for cvss in r.metrics.cvssMetricV31:
#   print(cvss)


# In[26]:


###################
# CVE PATCH TESTS #
###################

# # Display a sample with the specific patch link
# for cve in patched_cvssv31_cves[:3]:
#     print(cve.url)
#     # Find that specific patch link again for the printout
#     # patch_link = next((r.url for r in cve.references if "kernel.org" in r.url), "External Patch")
#     patch_link = next((r.url for r in cve.references if ("git.kernel.org/stable" in r.url) or ("torvalds/linux.git" in r.url)), "External Patch")
#     print(f"- {cve.id} | Patch: {patch_link}")
#     print()

# #############
# #############
# #############

# cve = patched_cvssv31_cves[0]
# print(patched_cvssv31_cves[0])
# print(patched_cvssv31_cves[0])
# print(patched_cvssv31_cves[0].url)

# print(len(getattr(cve, 'references', [])))
# for ref in getattr(cve, 'references', []):
#     url = ref.url.lower()

#     print(url)

#     if ("kernel.org" in url):
#       break


# In[27]:


##############
# TQDM TESTS #
##############

# import time
# from tqdm import tqdm

# # Just wrap your range or list with tqdm()
# for i in tqdm(range(100)):
#     time.sleep(0.05)  # Simulate your code processing here

