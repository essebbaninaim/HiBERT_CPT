import torch
from torch import nn, Tensor
from typing import Union, Tuple, List, Iterable, Dict
import logging
import gzip
from tqdm import tqdm
import numpy as np
import os
import json



class BiTEncoder(nn.Module):
    """CNN-layer with multiple kernel-sizes over the word embeddings"""

    def __init__(self, max_segment_length: int = 128, max_segments: int = 12, encoder_hidden_size: int = 768, intermediate_size: int = 3072):
        nn.Module.__init__(self)
        self.config_keys = ['max_segments','max_segment_length', 'encoder_hidden_size', 'intermediate_size']
        self.max_segment_length = max_segment_length
        self.max_segments = max_segments
        self.encoder_hidden_size = encoder_hidden_size
        self.intermediate_size = intermediate_size

        def sinusoidal_init(num_embeddings: int, embedding_dim: int):
            # keep dim 0 for padding token position encoding zero vector
            position_enc = np.array([
                [pos / np.power(10000, 2 * i / embedding_dim) for i in range(embedding_dim)]
                if pos != 0 else np.zeros(embedding_dim) for pos in range(num_embeddings)])

            position_enc[1:, 0::2] = np.sin(position_enc[1:, 0::2])  # dim 2i
            position_enc[1:, 1::2] = np.cos(position_enc[1:, 1::2])  # dim 2i+1
            return torch.from_numpy(position_enc).type(torch.FloatTensor)

        # Init sinusoidal positional embeddings
        self.seg_pos_embeddings = nn.Embedding(max_segments + 1, encoder_hidden_size,
                                                   padding_idx=0,
                                                   _weight=sinusoidal_init(max_segments + 1, encoder_hidden_size))
        # Init segment-wise transformer-based encoder
        self.seg_encoder = nn.Transformer(d_model=encoder_hidden_size,
                                              nhead=12,
                                              batch_first=True, dim_feedforward=intermediate_size,
                                              activation='gelu',
                                              dropout=0.1,
                                              layer_norm_eps=1e-12,
                                              num_encoder_layers=2, num_decoder_layers=0).encoder

        self.xl_seg_encoder = nn.Transformer(d_model=encoder_hidden_size,
                                          nhead=12,
                                          batch_first=True, dim_feedforward=intermediate_size,
                                          activation='gelu',
                                          dropout=0.1,
                                          layer_norm_eps=1e-12,
                                          num_encoder_layers=2, num_decoder_layers=0).encoder

        self.linear_bert = nn.Linear(encoder_hidden_size, 10)
        self.linear_xlnet = nn.Linear(encoder_hidden_size, 10)
        self.linear_combine = nn.Linear(encoder_hidden_size * 2, 10)

    def forward(self, features):
        # Gather CLS outputs per segment --> (4, 64, 768)
        bert_encoder_outputs = features['sentence_embedding_BERT']
        xlnet_encoder_outputs = features['sentence_embedding_xl']

        # Encode segments with segment-wise transformer
        seg_encoder_outputs = self.seg_encoder(bert_encoder_outputs)

        xl_seg_encoder_outputs = self.xl_seg_encoder(xlnet_encoder_outputs)

        combine_encoder = torch.cat([seg_encoder_outputs, xl_seg_encoder_outputs], 2)

        # Collect document representation

        combine_outputs, _ = torch.max(combine_encoder, 1)
        bert_outputs, _ = torch.max(bert_encoder_outputs, 1)
        xlnet_outputs, _ = torch.max(xl_seg_encoder_outputs, 1)

        combine_outputs = self.linear_combine(combine_outputs)
        bert_outputs = self.linear_bert(bert_outputs)
        xlnet_outputs = self.linear_xlnet(xlnet_outputs)

        #features.update({'sentence_embedding': outputs})
        features.update({'sentence_embedding_prediction': combine_outputs})
        features.update({'sentence_embedding_prediction_bert': bert_outputs})
        features.update({'sentence_embedding_prediction_xlnet': xlnet_outputs})
        return features

    def get_word_embedding_dimension(self) -> int:
        return self.embeddings_dimension

    def tokenize(self, text: str) -> List[int]:
        raise NotImplementedError()

    def save(self, output_path: str):
        with open(os.path.join(output_path, 'bitencoder_config.json'), 'w') as fOut:
            json.dump(self.get_config_dict(), fOut, indent=2)

        torch.save(self.state_dict(), os.path.join(output_path, 'pytorch_model.bin'))

    def get_config_dict(self):
        return {key: self.__dict__[key] for key in self.config_keys}

    @staticmethod
    def load(input_path: str):
        with open(os.path.join(input_path, 'bitencoder_config.json'), 'r') as fIn:
            config = json.load(fIn)

        weights = torch.load(os.path.join(input_path, 'pytorch_model.bin'), map_location=torch.device('cpu'))
        model = BiTEncoder(**config)
        model.load_state_dict(weights)
        return model

