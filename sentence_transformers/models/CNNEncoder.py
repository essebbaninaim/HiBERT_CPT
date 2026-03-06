import torch
from torch import nn, Tensor
from typing import Union, Tuple, List, Iterable, Dict
import logging
import gzip
from tqdm import tqdm
import numpy as np
import os
import json



class CNNEncoder(nn.Module):
    """CNN-layer with multiple kernel-sizes over the word embeddings"""

    def __init__(self, in_word_embedding_dimension: int = 768):
        nn.Module.__init__(self)
        self.config_keys = ['in_word_embedding_dimension']
        self.in_word_embedding_dimension = in_word_embedding_dimension

        in_channels = in_word_embedding_dimension

        self.seg_encoder_conv1 = nn.Conv1d(in_channels, 256, kernel_size=1, stride=1,
                                           padding=0)  # 256 channel resulting 768
        self.seg_encoder_conv2 = nn.Conv1d(in_channels, 256, kernel_size=3, stride=1, padding=1)
        self.seg_encoder_conv3 = nn.Conv1d(in_channels, 256, kernel_size=5, stride=1, padding=2)


    def forward(self, features):
        # Gather CLS outputs per segment --> (4, 64, 768)
        encoder_outputs = features['sentence_embedding']
        input_ids_reshape = features['input_ids_reshape']



        # average CLS token here

        # average CLS token here

        encoder_CNN_outputs1 = self.seg_encoder_conv1(encoder_outputs.transpose(1, -1))
        encoder_CNN_outputs2 = self.seg_encoder_conv2(encoder_outputs.transpose(1, -1))
        encoder_CNN_outputs3 = self.seg_encoder_conv3(encoder_outputs.transpose(1, -1))

        # encoder_CNN_outputs = torch.cat([encoder_CNN_outputs1, encoder_CNN_outputs2, encoder_CNN_outputs3], 1)
        encoder_CNN_outputs = torch.cat([encoder_CNN_outputs1, encoder_CNN_outputs2, encoder_CNN_outputs3],
                                        1).transpose(1, -1)
        # encoder_CNN_outputs_t = torch.cat([encoder_CNN_outputs1, encoder_CNN_outputs2, encoder_CNN_outputs3], 1).transpose(1, -1)

        # Linear Layer here

        # Collect document representation
        mean_output = torch.mean(encoder_CNN_outputs, 1)
        outputs, _ = torch.max(encoder_CNN_outputs, 1)


        # features['sentence_embedding'] = outputs

        #features.update({'sentence_embedding': outputs})
        features.update({'sentence_embedding': outputs})
        return features

    def get_word_embedding_dimension(self) -> int:
        return self.embeddings_dimension

    def tokenize(self, text: str) -> List[int]:
        raise NotImplementedError()

    def save(self, output_path: str):
        with open(os.path.join(output_path, 'CNNEncoder_config.json'), 'w') as fOut:
            json.dump(self.get_config_dict(), fOut, indent=2)

        torch.save(self.state_dict(), os.path.join(output_path, 'pytorch_model.bin'))

    def get_config_dict(self):
        return {key: self.__dict__[key] for key in self.config_keys}

    @staticmethod
    def load(input_path: str):
        with open(os.path.join(input_path, 'CNNEncoder_config.json'), 'r') as fIn:
            config = json.load(fIn)

        weights = torch.load(os.path.join(input_path, 'pytorch_model.bin'), map_location=torch.device('cpu'))
        model = CNNEncoder(**config)
        model.load_state_dict(weights)
        return model

