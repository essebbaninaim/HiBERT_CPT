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
parser.add_argument('--max_segments', type=int, default=32)
parser.add_argument('--max_seg_length', type=int, default=126)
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




from datasets import Dataset

train_dataset = load_dataset("lex_glue", name="scotus", split="train")
valid_dataset = load_dataset("lex_glue", name="scotus", split="validation")
test_dataset = load_dataset("lex_glue", name="scotus", split="test")

#train_dataset = Dataset.from_file(dataset_path + "/lex_glue-train.arrow")
#valid_dataset = Dataset.from_file(dataset_path + "/lex_glue-validation.arrow")
#test_dataset = Dataset.from_file(dataset_path + "/lex_glue-test.arrow")


padding = "max_length"

train_samples_scotus, test_samples_scotus, train_samples_scotus_v1 = [], [], []
train_label_list, train_text_list = [], []

#train_dataset
#train_set

#train_dataset = train_dataset.select(range(10))

#test_dataset = test_dataset.select(range(10))

def rearrange_labels_consecutive(train_lext_list, train_label_list):
    import numpy as np

    batch_size = 4
    while (len(train_label_list) > 0):


        population = list(set(train_label_list))
        current_batch_size = min(batch_size, len(population))
        #current_batch_size = min(batch_size, len(copy_list))
        sample_labels = random.sample(population, current_batch_size)
        selected_index = 0
        for label in sample_labels:
            for idx, slabel in enumerate(train_label_list):
                if (slabel == label):
                    selected_index = idx
                    break


            #filter_list_text.append(train_lext_list[selected_index])
            #filter_list_label.append(copy_list[selected_index])
            train_samples_scotus_v1.append(
                InputExample(texts=[train_lext_list[selected_index]], label=train_label_list[selected_index]))
            train_label_list.pop(selected_index)
            train_lext_list.pop(selected_index)

    return


def prepare_features_without_tokenize_v1(examples):

    #return rearranged_list
    for idx, text in enumerate(examples['text']):
        #num_paragraphs = cases[:max_segments]
        anchor_case_features = text
        case_label = examples["label"][idx]
        train_label_list.append(case_label)
        train_text_list.append(text)

        train_samples_scotus.append(InputExample(texts=[anchor_case_features],label=case_label))
    return None



def test_prepare_features_without_tokenize(examples):
    for idx, text in enumerate(examples['text']):
        prev_label_list = []
        #num_paragraphs = cases[:max_segments]
        anchor_case_features = text
        case_label = examples["label"][idx]


        test_samples_scotus.append(InputExample(texts=[anchor_case_features],label=case_label))
    return None


train_dataset.map(
        prepare_features_without_tokenize_v1,
        batched=True,
        desc="Running tokenizer on train dataset",
    )


rearrange_labels_consecutive(train_text_list, train_label_list)
#train_dataset.map(
#        prepare_features_without_tokenize,
#        batched=True,
#        desc="Running tokenizer on train dataset",
#    )


test_dataset.map(
        test_prepare_features_without_tokenize,
        batched=True,
        desc="Running tokenizer on train dataset",
    )

ncount = 3



for i in range(ncount):
  train_dataloader = DataLoader(train_samples_scotus, shuffle=False, batch_size=train_batch_size)
  test_dataloader = DataLoader(test_samples_scotus, shuffle=False, batch_size=train_batch_size)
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