import torch
from torch import nn, Tensor
from typing import Union, Tuple, List, Iterable, Dict
import logging
import gzip
from tqdm import tqdm
import numpy as np
import os
import json



class AvgEncoder(nn.Module):
    """CNN-layer with multiple kernel-sizes over the word embeddings"""

    def __init__(self,
                 pooling_mode_mean_max_chunk: bool = False,
                 pooling_mode_max_chunk: bool = False,
                 pooling_mode_mean_chunk: bool = True,
                 max_segments: int = 12):
        nn.Module.__init__(self)


        self.config_keys = ['max_segments', 'pooling_mode_mean_max_chunk', 'pooling_mode_max_chunk', 'pooling_mode_mean_chunk']

        self.max_segments = max_segments

        self.pooling_mode_max_chunk = pooling_mode_max_chunk
        self.pooling_mode_mean_chunk = pooling_mode_mean_chunk
        self.pooling_mode_mean_max_chunk = pooling_mode_mean_max_chunk


    def forward(self, features):
        # Gather CLS outputs per segment --> (4, 64, 768)
        encoder_outputs = features['sentence_embedding']
        #input_ids_reshape = features['input_ids_reshape']

        if self.pooling_mode_mean_chunk:
        # Collect document representation
            output = torch.mean(encoder_outputs, 1)
        if self.pooling_mode_max_chunk:
            output, _ = torch.max(encoder_outputs, 1)

        if self.pooling_mode_mean_max_chunk:
        # features['sentence_embedding'] = outputs
            mean_output = torch.mean(encoder_outputs, 1)
            max_output, _ = torch.max(encoder_outputs, 1)
            output = mean_output + max_output

        features.update({'sentence_embedding': output})
        return features

    def get_word_embedding_dimension(self) -> int:
        return self.embeddings_dimension

    def tokenize(self, text: str) -> List[int]:
        raise NotImplementedError()

    def save(self, output_path: str):
        with open(os.path.join(output_path, 'avgencoder_config.json'), 'w') as fOut:
            json.dump(self.get_config_dict(), fOut, indent=2)

        torch.save(self.state_dict(), os.path.join(output_path, 'pytorch_model.bin'))

    def get_config_dict(self):
        return {key: self.__dict__[key] for key in self.config_keys}

    @staticmethod
    def load(input_path: str):
        with open(os.path.join(input_path, 'avgencoder_config.json'), 'r') as fIn:
            config = json.load(fIn)

        weights = torch.load(os.path.join(input_path, 'pytorch_model.bin'), map_location=torch.device('cpu'))
        model = AvgEncoder(**config)
        model.load_state_dict(weights)
        return model

