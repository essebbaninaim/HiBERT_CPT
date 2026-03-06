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
from sentence_transformers.evaluation import LabelAccuracyEvaluator
import logging
from datetime import datetime
import sys
import os
import gzip
import csv


parser = argparse.ArgumentParser()

# Required arguments
parser.add_argument('--batch_size', type=int, default=4)
parser.add_argument('--max_segments', type=int, default=8)
parser.add_argument('--max_seg_length', type=int, default=510)
parser.add_argument('--dataset_path', default='dataset/lex_glue_local')
parser.add_argument('--do_SDDE', type=bool, default=False)
parser.add_argument('--do_SimCSE', type=bool, default=False)
parser.add_argument('--load_model_path', default='/home/cril/abro/output/SDDE_Embedding_ECHR')
parser.add_argument('--save_name', default='/home/cril/abro/output/SDDE_MLP_ECHR')

config = parser.parse_args()



# Read the dataset
train_batch_size = config.batch_size
max_seg_length = config.max_seg_length
max_segments = config.max_segments
dataset_path = config.dataset_path

model_save = config.save_name





model = SentenceTransformer(config.load_model_path)

word_embedding_model = model[0]

word_embedding_model.do_SimCSE = config.do_SimCSE
word_embedding_model.do_SSDE = config.do_SDDE

#print(model)

dan1 = models.FDense(in_features=768, out_features=768, activation = True)
layernorm1 = models.LayerNorm(dimension=768)
dan2 = models.FDense(in_features=768, out_features=768, activation = True)
layernorm2 = models.LayerNorm(dimension=768)
dan3 = models.FDense(in_features=768, out_features=768, activation = True)
layernorm3 = models.LayerNorm(dimension=768)
dan4 = models.Dense(in_features=768, out_features=100, activation = False)


trained_model = SentenceTransformer(modules=[word_embedding_model, model[1], dan1, layernorm1, dan2, layernorm2, dan3, layernorm3, dan4])
print(trained_model)

for param in model[0].parameters():
    param.requires_grad = False

for param in model[1].parameters():
    param.requires_grad = False

#for param in model[2].parameters():
#    param.requires_grad = True



from datasets import Dataset

train_dataset = load_dataset("lex_glue", name="scotus", split="train")
valid_dataset = load_dataset("lex_glue", name="scotus", split="validation")
test_dataset = load_dataset("lex_glue", name="scotus", split="test")


padding = "max_length"

label_list = list(range(100))
train_samples_eurlex, test_samples_eurlex = [], []


def prepare_features_without_tokenize(examples):
    for text, labels in zip(examples['text'], examples["labels"]):
        anchor_case_features = text
        case_label = [[1 if label in labels else 0 for label in label_list]]

        train_samples_eurlex.append(InputExample(texts=[anchor_case_features],label=case_label))
    return None


def test_prepare_features_without_tokenize(examples):
    for text, labels in zip(examples['text'], examples['labels']):
        case_label = [[1 if label in labels else 0 for label in label_list]]
        test_samples_eurlex.append(InputExample(texts=[text], label=case_label))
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


train_dataloader = DataLoader(train_samples_eurlex, shuffle=False, batch_size=train_batch_size)

test_dataloader = DataLoader(test_samples_eurlex, shuffle=False, batch_size=train_batch_size)



train_loss_intent = losses.SoftmaxLoss_Intent(model=trained_model)

warmup_steps = 0
# Configure the training
num_epochs = 20

evaluator_legalNLP_data = LabelAccuracyEvaluator(test_dataloader,  softmax_model=trained_model)


# Train the model
trained_model.fit(train_objectives=[(train_dataloader, train_loss_intent)],
          hbt='True',
          epochs=num_epochs,
          evaluator=evaluator_legalNLP_data,
          warmup_steps=warmup_steps,
          output_path=model_save
          )


