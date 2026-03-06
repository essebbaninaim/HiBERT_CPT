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


parser = argparse.ArgumentParser()

# Required arguments
parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--max_segments', type=int, default=8)
parser.add_argument('--max_seg_length', type=int, default=510)
parser.add_argument('--dataset_path', default='dataset/lex_glue_local')

config = parser.parse_args()



# Read the dataset
train_batch_size = config.batch_size
max_seg_length = config.max_seg_length
max_segments = config.max_segments
dataset_path = config.dataset_path

model_load = '/home/cril/abro/output/SDDE_embedding_scotus_MLP_classifier_v1'

#model_fine_tune_after_SDDD = '/content/drive/My Drive/train_ToBERTa_SDDE_embedding_after_SDDE_embedding'

# Load a pre-trained sentence transformer model


model = SentenceTransformer(model_load)


# waheed code start
#train_dataset = load_dataset("lex_glue", name="scotus", split="train", data_dir='data')

from datasets import Dataset


test_dataset = load_dataset("lex_glue", name="scotus", split="test")




train_samples_scotus, test_samples_scotus = [], []


def test_prepare_features_without_tokenize(examples):
    for idx, text in enumerate(examples['text']):
        #num_paragraphs = cases[:max_segments]
        anchor_case_features = text
        case_label = examples["label"][idx]

        test_samples_scotus.append(InputExample(texts=[anchor_case_features],label=case_label))
    return None


test_dataset.map(
        test_prepare_features_without_tokenize,
        batched=True,
        desc="Running tokenizer on train dataset",
    )



test_dataloader = DataLoader(test_samples_scotus, shuffle=False, batch_size=train_batch_size)

evaluator_legalNLP_data = LabelAccuracyEvaluator_binary(test_dataloader,  softmax_model=model)


evaluator_legalNLP_data = LabelAccuracyEvaluator_binary(test_dataloader,  softmax_model=model)




##############################################################################
#
# Load the stored model and evaluate its performance on STS benchmark dataset
#
##############################################################################

model.evaluate(evaluator_legalNLP_data, output_path = model_load + '/test')