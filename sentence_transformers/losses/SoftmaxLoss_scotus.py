import torch
from torch import nn, Tensor
from typing import Union, Tuple, List, Iterable, Dict
from ..SentenceTransformer import SentenceTransformer
import logging

class SoftmaxLoss_scotus(nn.Module):
    def __init__(self,
                 model: SentenceTransformer,
                 ):
        super(SoftmaxLoss_scotus, self).__init__()
        self.model = model
        #self.num_labels = 6

        #self.classifier = nn.Linear(1536, num_labels)

    def forward(self, sentence_features: Iterable[Dict[str, Tensor]], labels: Tensor):
        #reps = [self.model(sentence_feature)['sentence_embedding_prediction'] for sentence_feature in sentence_features]
        #rep_a, rep_b = reps
        reps = self.model(sentence_features[0])['sentence_embedding_prediction']

        device = "cuda" if torch.cuda.is_available() else "cpu"
        #logging.info("Scotus Classification loss")

        #labels = torch.tensor(labels, dtype=torch.long, device=device)

        #output = self.classifier(features)
        loss_fct = nn.CrossEntropyLoss()

        if labels is not None:
            loss = loss_fct(reps, labels)
            return loss
        else:
            return reps, features