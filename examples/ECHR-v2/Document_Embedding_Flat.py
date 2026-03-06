"""
The system trains BERT (or any other transformer model like RoBERTa, DistilBERT etc.) on the SNLI + MultiNLI (AllNLI) dataset
with softmax loss function. At every 1000 training steps, the model is evaluated on the
STS benchmark dataset

"""
# test update local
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
parser.add_argument('--model_name', default='bert-base-uncased')
parser.add_argument('--batch_size', type=int, default=4)
parser.add_argument('--max_segments', type=int, default=32)
parser.add_argument('--max_seg_length', type=int, default=126)
parser.add_argument('--dataset_path', default='../dataset/lex_glue_local')
parser.add_argument('--save_name', default='/home/cril/abro/output/Document_embedding_MLP_ECHR')

config = parser.parse_args()

model_name = config.model_name


# Read the dataset
train_batch_size = config.batch_size
max_seg_length = config.max_seg_length
max_segments = config.max_segments
dataset_path = config.dataset_path
save_name = config.save_name


model_save = save_name



#model_save = '/home/cril/abro/output/Document_embedding_MLP_ECHR'
#model_save = '/content/drive/My Drive/Long_Document_embedding_MLP_ECHR_1024'


word_embedding_model = models.HiTransformer(model_name, max_seq_length =max_seg_length, max_segments=max_segments)
document_embedding_model = models.AvgEncoder(pooling_mode_mean_max_chunk = 'False', pooling_mode_mean_chunk = 'False', pooling_mode_max_chunk = 'True')
dan1 = models.FDense(in_features=768, out_features=768, activation = True)
layernorm1 = models.LayerNorm(dimension=768)
dan2 = models.FDense(in_features=768, out_features=768, activation = True)
layernorm2 = models.LayerNorm(dimension=768)
dan3 = models.FDense(in_features=768, out_features=768, activation = True)
layernorm3 = models.LayerNorm(dimension=768)

dan4 = models.Dense(in_features=768, out_features=10, activation = False)


trained_model = SentenceTransformer(modules=[word_embedding_model, document_embedding_model, dan1, layernorm1, dan2, layernorm2, dan3, layernorm3, dan4])
print(trained_model)

for param in trained_model[0].parameters():
    param.requires_grad = False





#exit()
from datasets import Dataset

train_dataset = load_dataset("lex_glue", name="scotus", split="train")
valid_dataset = load_dataset("lex_glue", name="scotus", split="validation")
test_dataset = load_dataset("lex_glue", name="scotus", split="test")

#train_dataset = Dataset.from_file(dataset_path + "/lex_glue-train.arrow")
#valid_dataset = Dataset.from_file(dataset_path + "/lex_glue-validation.arrow")
#test_dataset = Dataset.from_file(dataset_path + "/lex_glue-test.arrow")


label_list = list(range(10))
num_labels = len(label_list)
padding = "max_length"



train_samples_echr, eval_samples_echr, test_samples_echr = [], [], []

label_list = list(range(10))

def prepare_features_without_tokenize(examples):
    for facts, labels in zip(examples['text'], examples["labels"]):
        combine_fact = ''
        for fact in facts:
            combine_fact = ' '.join([combine_fact, fact])

        case_label = [[1 if label in labels else 0 for label in label_list]]

        train_samples_echr.append(InputExample(texts=[combine_fact], label=case_label))
    return None



def prepare_validation_features_without_tokenize(examples):
    for facts, labels in zip(examples['text'], examples["labels"]):
        combine_fact = ''
        for fact in facts:
            combine_fact = ' '.join([combine_fact, fact])

        case_label = [[1 if label in labels else 0 for label in label_list]]

        eval_samples_echr.append(InputExample(texts=[combine_fact], label=case_label))
    return None

def test_prepare_features_without_tokenize(examples):
    for facts, labels in zip(examples['text'], examples["labels"]):
        combine_fact = ''
        for fact in facts:
            combine_fact = ' '.join([combine_fact, fact])
        case_label = [[1 if label in labels else 0 for label in label_list]]

        test_samples_echr.append(InputExample(texts=[combine_fact], label=case_label))
    return None

train_dataset = train_dataset.select(range(9000))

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


train_dataloader = DataLoader(train_samples_echr, shuffle=False, batch_size=train_batch_size)

#validation_dataloader = DataLoader(eval_samples_echr, shuffle=False, batch_size=train_batch_size)

test_echr_dataloader = DataLoader(test_samples_echr, shuffle=False, batch_size=train_batch_size)


train_loss_intent = losses.SoftmaxLoss_Intent(model=trained_model)

# Configure the training
num_epochs = 20


warmup_steps = math.ceil(len(train_dataloader) * num_epochs * 0.1) #10% of train data for warm-up
warmup_steps = 0
logging.info("Warmup-steps: {}".format(warmup_steps))

#valid_evaluator_legalNLP_data = LabelAccuracyEvaluator(validation_dataloader, dataset_split = 'validation', softmax_model=trained_model)
evaluator_legalNLP_data = LabelAccuracyEvaluator(test_echr_dataloader, dataset_split = 'test', softmax_model=trained_model)


# Train the model
trained_model.fit(train_objectives=[(train_dataloader, train_loss_intent)],
          hbt=True,
          epochs=num_epochs,
          evaluator=evaluator_legalNLP_data,
          warmup_steps=warmup_steps,
          output_path=model_save
          )


