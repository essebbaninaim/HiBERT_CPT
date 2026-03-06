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
parser.add_argument('--do_SDDE', type=bool, default=False)
parser.add_argument('--do_SimCSE', type=bool, default=False)
parser.add_argument('--dataset_path', default='dataset/lex_glue_local')
parser.add_argument('--save_name', default='/home/cril/abro/output/SDDE_embedding_ECHR')


config = parser.parse_args()


model_name = config.model_name

# Read the dataset
train_batch_size = config.batch_size
max_seg_length = config.max_seg_length
max_segments = config.max_segments
dataset_path = config.dataset_path
save_name = config.save_name


model_save = save_name


# Use Huggingface/transformers model (like BERT, RoBERTa, XLNet, XLM-R) for mapping tokens to embeddings
word_embedding_model = models.HiTransformer(model_name, max_seq_length =max_seg_length, max_segments=max_segments,
                                               do_SimCSE = config.do_SimCSE, do_SSDE = config.do_SDDE)
document_embedding_model = models.AvgEncoder()



trained_model = SentenceTransformer(modules=[word_embedding_model, document_embedding_model])
print(trained_model)

from datasets import Dataset

train_dataset = load_dataset("lex_glue", name="ecthr_a", split="train", data_dir='data')
valid_dataset = load_dataset("lex_glue", name="ecthr_a", split="validation", data_dir='data')
test_dataset = load_dataset("lex_glue", name="ecthr_a", split="test", data_dir='data')

#train_dataset = Dataset.from_file(dataset_path + "/lex_glue-train.arrow")
#valid_dataset = Dataset.from_file(dataset_path + "/lex_glue-validation.arrow")
#test_dataset = Dataset.from_file(dataset_path + "/lex_glue-test.arrow")

label_list = list(range(10))
num_labels = len(label_list)
padding = "max_length"

train_contra_samples_echr, eval_samples_echr, test_samples_echr = [], [], []



def prepare_features_without_tokenize_ESim(examples):
    for facts, labels in zip(examples['text'], examples["labels"]):
        combine_fact = ''
        for fact in facts:
            combine_fact = ' '.join([combine_fact, fact])

        new_sent1 = []
        dup_rate = 0.05

        sent_list = combine_fact.split(' ')
        sent_len = len(sent_list)
        if sent_len > 0:
            add_len = random.randrange(min(10, sent_len, max(2, int(dup_rate * sent_len))))
            dup = sorted(random.sample(range(0, sent_len - 1), add_len))
            for i in dup:
                sent_list[i] = sent_list[i] + ' ' + sent_list[i]
            new_sent1.append(' '.join(sent_list))
        case_label = [[1 if label in labels else 0 for label in label_list]]

        train_contra_samples_echr.append(InputExample(texts=[combine_fact, new_sent1[0]], label=case_label))
    return None


train_contra_dataset = train_dataset.select(range(9000))


train_contra_dataset.map(
        prepare_features_without_tokenize_ESim,
        batched=True,
        desc="Running tokenizer on train dataset",
    )

ncount = 3


for i in range(ncount):
    train_contra_dataloader = DataLoader(train_contra_samples_echr, shuffle=False, batch_size=train_batch_size)

    logging.info("training loop: {}".format(i))
    # Configure the training
    num_epochs = 1
    warmup_steps = 0

    train_contra_loss = losses.MultipleNegativesRankingLoss(trained_model)
    trained_model.fit(train_objectives=[(train_contra_dataloader, train_contra_loss)],
                      hbt='True',
                      epochs=num_epochs,
                      warmup_steps=warmup_steps,
                      output_path=model_save
                      )