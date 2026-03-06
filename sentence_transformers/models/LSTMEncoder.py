import torch
from torch import nn, Tensor
from typing import Union, Tuple, List, Iterable, Dict
import logging
import gzip
from tqdm import tqdm
import numpy as np
import os
import json



class LSTMEncoder(nn.Module):
    """CNN-layer with multiple kernel-sizes over the word embeddings"""

    def __init__(self, word_embedding_dimension: int, hidden_dim: int):
        nn.Module.__init__(self)
        self.config_keys = ['word_embedding_dimension','hidden_dim']
        self.word_embedding_dimension = word_embedding_dimension
        self.hidden_dim = hidden_dim

        self.lstm_encoder = nn.LSTM(word_embedding_dimension,
                                    hidden_dim,
                                    num_layers=1,
                                    bidirectional=True,
                                    dropout=0.1,
                                    batch_first=True)


    def forward(self, features):
        # Gather CLS outputs per segment --> (4, 64, 768)
        encoder_outputs = features['sentence_embedding']
        input_ids_reshape = features['input_ids_reshape']



        #encoder_LSTM_outputs, (h_n, c_n) = self.lstm_encoder(encoder_outputs)


        #lstm_outputs, _ = torch.max(encoder_LSTM_outputs, 1)  # max-pooling over LSTM output

        # features['sentence_embedding'] = outputs

        # ********* Code for padded sequence Start ******** #

        # Infer real segments, i.e., mask paddings
        seg_mask = (torch.sum(input_ids_reshape, 2) != 0).to(input_ids_reshape.dtype)

        segment_length = torch.sum(seg_mask, 1)

        #segment_length = segment_length.to(torch.int64)

        packed = nn.utils.rnn.pack_padded_sequence(encoder_outputs, segment_length, batch_first=True,
                                                   enforce_sorted=False)
        packed = self.lstm_encoder(packed)
        unpack = nn.utils.rnn.pad_packed_sequence(packed[0], batch_first=True)[0]

        lstm_outputs, _ = torch.max(unpack, 1)

        # ********* Code for padded sequence End ******** #

        #features.update({'sentence_embedding': outputs})
        features.update({'sentence_embedding': lstm_outputs})
        return features

    def get_word_embedding_dimension(self) -> int:
        return self.embeddings_dimension

    def tokenize(self, text: str) -> List[int]:
        raise NotImplementedError()

    def save(self, output_path: str):
        with open(os.path.join(output_path, 'lstmencoder_config.json'), 'w') as fOut:
            json.dump(self.get_config_dict(), fOut, indent=2)

        torch.save(self.state_dict(), os.path.join(output_path, 'pytorch_model.bin'))

    def get_config_dict(self):
        return {key: self.__dict__[key] for key in self.config_keys}

    @staticmethod
    def load(input_path: str):
        with open(os.path.join(input_path, 'lstmencoder_config.json'), 'r') as fIn:
            config = json.load(fIn)

        weights = torch.load(os.path.join(input_path, 'pytorch_model.bin'), map_location=torch.device('cpu'))
        model = LSTMEncoder(**config)
        model.load_state_dict(weights)
        return model

