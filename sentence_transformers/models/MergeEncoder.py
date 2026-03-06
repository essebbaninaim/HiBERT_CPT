import torch
from torch import nn, Tensor
from typing import Union, Tuple, List, Iterable, Dict
import logging
import gzip
from tqdm import tqdm
import numpy as np
import os
import json



class MergeEncoder(nn.Module):
    """CNN-layer with multiple kernel-sizes over the word embeddings"""

    def __init__(self, max_segments: int = 12):
        nn.Module.__init__(self)
        self.config_keys = ['max_segments']

        self.max_segments = max_segments


    def forward(self, features):
        # Gather CLS outputs per segment --> (4, 64, 768)
        #encoder_outputs_lstm = features['sentence_embedding_lstm']
        encoder_outputs_CLS = features['sentence_embedding_v1']
        encoder_outputs_cnn = features['sentence_embedding_v2']


        outputs = torch.cat([encoder_outputs_CLS, encoder_outputs_cnn], 1)


        # features['sentence_embedding'] = outputs

        #features.update({'sentence_embedding': outputs})
        features.update({'sentence_embedding': outputs})
        return features

    def get_word_embedding_dimension(self) -> int:
        return self.embeddings_dimension

    def tokenize(self, text: str) -> List[int]:
        raise NotImplementedError()

    def save(self, output_path: str):
        with open(os.path.join(output_path, 'mergeencoder_config.json'), 'w') as fOut:
            json.dump(self.get_config_dict(), fOut, indent=2)

        torch.save(self.state_dict(), os.path.join(output_path, 'pytorch_model.bin'))

    def get_config_dict(self):
        return {key: self.__dict__[key] for key in self.config_keys}

    @staticmethod
    def load(input_path: str):
        with open(os.path.join(input_path, 'mergeencoder_config.json'), 'r') as fIn:
            config = json.load(fIn)

        weights = torch.load(os.path.join(input_path, 'pytorch_model.bin'), map_location=torch.device('cpu'))
        model = MergeEncoder(**config)
        model.load_state_dict(weights)
        return model

