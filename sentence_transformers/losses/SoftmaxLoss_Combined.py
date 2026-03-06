import torch
from torch import nn, Tensor
from typing import Union, Tuple, List, Iterable, Dict
from ..SentenceTransformer import SentenceTransformer
import logging

class SoftmaxLoss_Combined(nn.Module):
    def __init__(self,
                 model: SentenceTransformer,
                 ):
        super(SoftmaxLoss_Combined, self).__init__()
        self.model = model
        #self.num_labels = 6

        #self.classifier = nn.Linear(768, 10)

    def forward(self, sentence_features: Iterable[Dict[str, Tensor]], labels: Tensor):
        #rep_a, rep_b = reps

        rep_bert = self.model(sentence_features[0])['sentence_embedding_prediction_bert']
        rep_xlnet = self.model(sentence_features[0])['sentence_embedding_prediction_xlnet']
        rep_combine = self.model(sentence_features[0])['sentence_embedding_prediction']


        device = "cuda" if torch.cuda.is_available() else "cpu"

        #labels = torch.tensor(labels, dtype=torch.long, device=device)

        #output = self.classifier(logits)
        

        loss_fct = nn.BCEWithLogitsLoss()
        if labels is not None:
            bert_loss = loss_fct(rep_bert, labels.float().view(-1, 10))
            xlnet_loss = loss_fct(rep_xlnet, labels.float().view(-1, 10))
            combine_loss = loss_fct(rep_combine, labels.float().view(-1, 10))
            loss = bert_loss + xlnet_loss + combine_loss

            return loss
        else:
            return rep

        