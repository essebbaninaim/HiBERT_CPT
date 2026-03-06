"""
The system trains BERT (or any other transformer model like RoBERTa, DistilBERT etc.) on the SNLI + MultiNLI (AllNLI) dataset
with softmax loss function. At every 1000 training steps, the model is evaluated on the
STS benchmark dataset

"""
from torch.utils.data import DataLoader
from datasets import load_dataset
import random
import argparse
from transformers import (
    AutoConfig,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    DataCollatorWithPadding,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

import math
from sentence_transformers import models, losses
from sentence_transformers import LoggingHandler, SentenceTransformer, util, InputExample
from sentence_transformers.evaluation import LabelAccuracyEvaluator, LabelAccuracyEvaluator_binary
import logging
from datetime import datetime
import sys
import os
import gzip
import csv

#### Just some code to print debug information to stdout
logging.basicConfig(format='%(asctime)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO,
                    handlers=[LoggingHandler()])
#### /print debug information to stdout


parser = argparse.ArgumentParser()

# Required arguments
parser.add_argument('--model_name', default='bert-base-uncased')
parser.add_argument('--batch_size', type=int, default=4)
parser.add_argument('--max_segments', type=int, default=8)
parser.add_argument('--max_seg_length', type=int, default=510)
parser.add_argument('--dataset_path', default='dataset/lex_glue_local')
parser.add_argument('--do_SDDE', type=bool, default=False)
parser.add_argument('--do_SimCSE', type=bool, default=False)
parser.add_argument('--save_name', default='/home/cril/abro/output/SDDE_embedding_scotus')


config = parser.parse_args()


model_name = config.model_name

# Read the dataset
train_batch_size = config.batch_size
max_seg_length = config.max_seg_length
max_segments = config.max_segments
dataset_path = config.dataset_path

do_SimCSE = config.do_SimCSE
do_SDDE = config.do_SDDE


model_save = config.save_name

# Use Huggingface/transformers model (like BERT, RoBERTa, XLNet, XLM-R) for mapping tokens to embeddings
word_embedding_model = models.HiTransformer(model_name, max_seq_length =max_seg_length, max_segments=max_segments,
                                               do_SimCSE = do_SimCSE, do_SSDE = do_SDDE)

document_embedding_model = models.AvgEncoder()



trained_model = SentenceTransformer(modules=[word_embedding_model, document_embedding_model])
print(trained_model)



# waheed code start
#train_dataset = load_dataset("lex_glue", name="scotus", split="train", data_dir='data')

from datasets import load_dataset
train_dataset = load_dataset("csv", data_files="examples/MIMIC-v2/MIMIC_train_file.csv")
valid_dataset = load_dataset("csv", data_files="examples/MIMIC-v2/MIMIC_valid_file.csv")
test_dataset = load_dataset("csv", data_files="examples/MIMIC-v2/MIMIC_test_file.csv")


padding = "max_length"

train_samples_mimic, test_samples_mimic = [], []



def get_labels():
    return {"001-139": 0, "140-239": 1, "240-279": 2, "280-289": 3, "290-319": 4,
            "320-389": 5, "390-459": 6, "460-519": 7, "520-579": 8, "580-629": 9,
            "630-679": 10, "680-709": 11, "710-739": 12, "740-759": 13, "760-779": 14,
            "780-799": 15, "800-999": 16, "V01-V91": 17, "E000-E999": 18
            }

label_list = list(range(19))

def prepare_features_without_tokenize(examples):
    from ast import literal_eval
    for text, case_label in zip(examples['text'], examples["label"]):
        case_label = literal_eval(case_label)
        case_label = [[1 if label in case_label else 0 for label in label_list]]
        train_samples_mimic.append(InputExample(texts=[text],label=case_label))
    return None


def test_prepare_features_without_tokenize(examples):
    from ast import literal_eval
    for text, case_label in zip(examples['text'], examples["label"]):
        case_label = literal_eval(case_label)
        case_label = [[1 if label in case_label else 0 for label in label_list]]
        test_samples_mimic.append(InputExample(texts=[text], label=case_label))

    return None

train_dataset.map(
        prepare_features_without_tokenize,
        batched=True,
        desc="Running tokenizer on train dataset",
    )

test_dataset.map(
        test_prepare_features_without_tokenize,
        batched=True,
        desc="Running tokenizer on train dataset",
    )



ncount = 1
if do_SDDE == True:
    ncount = 3


for i in range(ncount):
  train_dataloader = DataLoader(train_samples_mimic, shuffle=False, batch_size=train_batch_size)
  logging.info("training loop: {}".format(i))
  # Configure the training
  num_epochs = 1
  warmup_steps = 0
  train_contra_loss = losses.MultipleNegativesRankingLoss(trained_model)
  trained_model.fit(train_objectives=[(train_dataloader, train_contra_loss)],
              hbt='True',
              epochs=num_epochs,
              warmup_steps=warmup_steps,
              output_path=model_save
              )

