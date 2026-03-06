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

model_save_path = '/home/cril/abro/output/AvgBERT_SimCSE_scotus_Embedding'

# Use Huggingface/transformers model (like BERT, RoBERTa, XLNet, XLM-R) for mapping tokens to embeddings
word_embedding_model = models.HiTransformer(model_name, max_seq_length =max_seg_length, max_segments=max_segments)
document_embedding_model = models.AvgEncoder()



trained_model = SentenceTransformer(modules=[word_embedding_model, document_embedding_model])
print(trained_model)




from datasets import Dataset

train_dataset = load_dataset("lex_glue", name="scotus", split="train")
valid_dataset = load_dataset("lex_glue", name="scotus", split="validation")
test_dataset = load_dataset("lex_glue", name="scotus", split="test")

#train_dataset = Dataset.from_file(dataset_path + "/lex_glue-train.arrow")
#valid_dataset = Dataset.from_file(dataset_path + "/lex_glue-validation.arrow")
#test_dataset = Dataset.from_file(dataset_path + "/lex_glue-test.arrow")


padding = "max_length"

train_samples_scotus, test_samples_scotus = [], []

#train_dataset
#train_set

#train_dataset = train_dataset.select(range(10))

#test_dataset = test_dataset.select(range(10))

def prepare_features_without_tokenize(examples):
    case_template = ['PAD ' * max_seg_length]
    for idx, text in enumerate(examples['text']):
        anchor_case_features = text
        case_label = examples["label"][idx]

        train_samples_scotus.append(InputExample(texts=[anchor_case_features],label=case_label))
    return None

def prepare_features_without_tokenize_ESim(examples):
    for idx, text in enumerate(examples['text']):
        new_sent1 = []
        anchor_case_features = text
        dup_rate = 0.05

        sent_list = text.split(' ')
        sent_len = len(sent_list)
        if sent_len > 0:
            add_len = random.randrange(min(10, sent_len, max(2, int(dup_rate * sent_len))))
            dup = sorted(random.sample(range(0, sent_len - 1), add_len))
            for i in dup:
                sent_list[i] = sent_list[i] + ' ' + sent_list[i]
            new_sent1.append(' '.join(sent_list))

        case_label = examples["label"][idx]

        train_samples_scotus.append(InputExample(texts=[anchor_case_features, new_sent1[0]],label=case_label))
    return None



def test_prepare_features_without_tokenize(examples):
    case_template = ['PAD ' * max_seg_length]
    for idx, text in enumerate(examples['text']):
        #num_paragraphs = cases[:max_segments]
        anchor_case_features = text
        case_label = examples["label"][idx]

        test_samples_scotus.append(InputExample(texts=[anchor_case_features],label=case_label))
    return None

train_dataset.map(
        prepare_features_without_tokenize_ESim,
        batched=True,
        desc="Running tokenizer on train dataset",
    )

test_dataset.map(
        test_prepare_features_without_tokenize,
        batched=True,
        desc="Running tokenizer on train dataset",
    )




for i in range(1):
  train_dataloader = DataLoader(train_samples_scotus, shuffle=True, batch_size=train_batch_size)
  test_dataloader = DataLoader(test_samples_scotus, shuffle=False, batch_size=train_batch_size)
  logging.info("training loop: {}".format(i))
  # Configure the training
  num_epochs = 1
  warmup_steps = 0
  valid_evaluator_legalNLP_data = LabelAccuracyEvaluator(test_dataloader, dataset_split = 'validation', softmax_model=trained_model)
  train_contra_loss = losses.MultipleNegativesRankingLoss(trained_model)
  trained_model.fit(train_objectives=[(train_dataloader, train_contra_loss)],
              hbt='True',
              epochs=num_epochs,
              warmup_steps=warmup_steps,
              output_path=model_save_path
              )
