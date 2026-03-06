from torch import nn
from transformers import AutoModel, AutoTokenizer, AutoConfig, T5Config, MT5Config
import json
from typing import List, Dict, Optional, Union, Tuple
import os

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import numpy as np
from torch import nn
from transformers.file_utils import ModelOutput

@dataclass
class SimpleOutput(ModelOutput):
    last_hidden_state: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    cross_attentions: Optional[Tuple[torch.FloatTensor]] = None


def sinusoidal_init(num_embeddings: int, embedding_dim: int):
    # keep dim 0 for padding token position encoding zero vector
    position_enc = np.array([
        [pos / np.power(10000, 2 * i / embedding_dim) for i in range(embedding_dim)]
        if pos != 0 else np.zeros(embedding_dim) for pos in range(num_embeddings)])

    position_enc[1:, 0::2] = np.sin(position_enc[1:, 0::2])  # dim 2i
    position_enc[1:, 1::2] = np.cos(position_enc[1:, 1::2])  # dim 2i+1
    return torch.from_numpy(position_enc).type(torch.FloatTensor)



class HBT(nn.Module):
    """Huggingface AutoModel to generate token embeddings.
    Loads the correct class, e.g. BERT / RoBERTa etc.

    :param model_name_or_path: Huggingface models name (https://huggingface.co/models)
    :param max_seq_length: Truncate any inputs longer than max_seq_length
    :param model_args: Arguments (key, value pairs) passed to the Huggingface Transformers model
    :param cache_dir: Cache dir for Huggingface Transformers to store/load models
    :param tokenizer_args: Arguments (key, value pairs) passed to the Huggingface Tokenizer model
    :param do_lower_case: If true, lowercases the input (independent if the model is cased or not)
    :param tokenizer_name_or_path: Name or path of the tokenizer. When None, then model_name_or_path is used
    """

    def __init__(self, model_name_or_path: str, max_seq_length: Optional[int] = None,
                 model_args: Dict = {}, cache_dir: Optional[str] = None,
                 tokenizer_args: Dict = {}, do_lower_case: bool = False,
                 tokenizer_name_or_path : str = None):
        super(HBT, self).__init__()
        self.config_keys = ['max_seq_length', 'do_lower_case']
        self.do_lower_case = do_lower_case
        supported_models = ['bert', 'roberta', 'deberta']
        self.auto_model = AutoModel.from_pretrained('bert-base-uncased')

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path if tokenizer_name_or_path is not None else model_name_or_path, cache_dir=cache_dir, **tokenizer_args)
        max_segment_length = 128
        # Pre-trained segment (token-wise) encoder, e.g., BERT
        self.encoder = AutoModel.from_pretrained('bert-base-uncased')
        encoder_hidden_size = 768
        intermediate_size = 3072
        hidden_act = 'gelu'
        hidden_dropout_prob = 0.1
        # Specs for the segment-wise encoder
        self.hidden_size = encoder_hidden_size
        self.max_segments = 6
        max_segments = 6
        self.max_segment_length = max_segment_length
        self.max_seq_length = 128



        # Init sinusoidal positional embeddings
        self.seg_pos_embeddings = nn.Embedding(max_segments + 1, encoder_hidden_size,
                                               padding_idx=0,
                                               _weight=sinusoidal_init(max_segments + 1, encoder_hidden_size))
        # Init segment-wise transformer-based encoder
        self.seg_encoder = nn.Transformer(d_model=encoder_hidden_size,
                                          nhead=12,
                                          batch_first=True, dim_feedforward=intermediate_size,
                                          activation=hidden_act,
                                          dropout=hidden_dropout_prob,
                                          layer_norm_eps=1e-12,
                                          num_encoder_layers=2, num_decoder_layers=0).encoder

    def _load_model(self, model_name_or_path, config, cache_dir, **model_args):
        """Loads the transformer model"""
        if isinstance(config, T5Config):
            self._load_t5_model(model_name_or_path, config, cache_dir, **model_args)
        elif isinstance(config, MT5Config):
            self._load_mt5_model(model_name_or_path, config, cache_dir, **model_args)
        else:
            self.auto_model = AutoModel.from_pretrained(model_name_or_path, config=config, cache_dir=cache_dir, **model_args)

    def _load_t5_model(self, model_name_or_path, config, cache_dir, **model_args):
        """Loads the encoder model from T5"""
        from transformers import T5EncoderModel
        T5EncoderModel._keys_to_ignore_on_load_unexpected = ["decoder.*"]
        self.auto_model = T5EncoderModel.from_pretrained(model_name_or_path, config=config, cache_dir=cache_dir, **model_args)

    def _load_mt5_model(self, model_name_or_path, config, cache_dir, **model_args):
        """Loads the encoder model from T5"""
        from transformers import MT5EncoderModel
        MT5EncoderModel._keys_to_ignore_on_load_unexpected = ["decoder.*"]
        self.auto_model = MT5EncoderModel.from_pretrained(model_name_or_path, config=config, cache_dir=cache_dir, **model_args)

    def __repr__(self):
        return "Transformer({}) with Transformer model: {} ".format(self.get_config_dict(), self.auto_model.__class__.__name__)

    def org_forward(self, features):
        """Returns token_embeddings, cls_token"""
        trans_features = {'input_ids': features['input_ids'], 'attention_mask': features['attention_mask']}
        if 'token_type_ids' in features:
            trans_features['token_type_ids'] = features['token_type_ids']

        output_states = self.auto_model(**trans_features, return_dict=False)
        output_tokens = output_states[0]

        features.update({'token_embeddings': output_tokens, 'attention_mask': features['attention_mask']})

        if self.auto_model.config.output_hidden_states:
            all_layer_idx = 2
            if len(output_states) < 3: #Some models only output last_hidden_states and all_hidden_states
                all_layer_idx = 1

            hidden_states = output_states[all_layer_idx]
            features.update({'all_layer_embeddings': hidden_states})

        return features

    def forward(self,
                features=None,
                ):
        # Hypothetical Example
        # Batch of 4 documents: (batch_size, n_segments, max_segment_length) --> (4, 64, 128)
        # BERT-BASE encoder: 768 hidden units


        output_dict = {}
        input_ids_reshape = torch.stack((features[0]['input_ids'],
                                         features[1]['input_ids'],
                                         features[2]['input_ids'],
                                         features[3]['input_ids']), dim=0,)

        attention_mask_reshape = torch.stack((features[0]['attention_mask'],
                                         features[1]['attention_mask'],
                                         features[2]['attention_mask'],
                                         features[3]['attention_mask']), dim=0,)

        token_type_ids_reshape = torch.stack((features[0]['token_type_ids'],
                                         features[1]['token_type_ids'],
                                         features[2]['token_type_ids'],
                                         features[3]['token_type_ids']), dim=0,)

        input_ids_reshape2 = input_ids_reshape.contiguous().view(-1, input_ids_reshape.size(-1))
        attention_mask_reshape2 = attention_mask_reshape.contiguous().view(-1, attention_mask_reshape.size(-1))
        token_type_ids_reshape2 = token_type_ids_reshape.contiguous().view(-1, token_type_ids_reshape.size(-1))

        encoder_outputs = self.encoder(input_ids=input_ids_reshape2,
                                           attention_mask=attention_mask_reshape2,
                                           token_type_ids=token_type_ids_reshape2)[0]


        # Reshape back to (batch_size, n_segments, max_segment_length, output_size) --> (4, 64, 128, 768)
        encoder_outputs = encoder_outputs.contiguous().view(input_ids_reshape.size(0), self.max_segments,
                                                            self.max_segment_length,
                                                            self.hidden_size)

        # Gather CLS outputs per segment --> (4, 64, 768)
        encoder_outputs = encoder_outputs[:, :, 0]

        # Infer real segments, i.e., mask paddings
        seg_mask = (torch.sum(input_ids_reshape, 2) != 0).to(input_ids_reshape.dtype)
        # Infer and collect segment positional embeddings
        seg_positions = torch.arange(1, self.max_segments + 1).to(input_ids_reshape.device) * seg_mask
        # Add segment positional embeddings to segment inputs
        encoder_outputs += self.seg_pos_embeddings(seg_positions)

        # Encode segments with segment-wise transformer
        seg_encoder_outputs = self.seg_encoder(encoder_outputs)

        # Collect document representation
        mean_output = torch.mean(seg_encoder_outputs, 1)
        outputs, _ = torch.max(seg_encoder_outputs, 1)
        output_dict.update({'sentence_embedding': outputs})
        SimpleOutput(last_hidden_state=outputs, hidden_states=outputs)
        #features['sentence_embedding'] = outputs

        return output_dict

        #return outputs
        #return SimpleOutput(last_hidden_state=outputs, hidden_states=outputs)

    def get_word_embedding_dimension(self) -> int:
        bert_hidden_size = 768
        return bert_hidden_size

    def tokenize(self, texts: Union[List[str], List[Dict], List[Tuple[str, str]]]):
        """
        Tokenizes a text and maps tokens to token-ids
        """
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        max_seg_length = 128
        max_segments = 6
        case_template = [[0] * max_seg_length]
        padding = "max_length"

        output = {}
        batch_out = []


        for text in texts:
            features = {'input_ids': [], 'attention_mask': [], 'token_type_ids': []}
            for cases in text:
                #to_tokenize = cases #[texts]
                token_features = tokenizer(cases, padding=padding, max_length=max_seg_length, truncation=True)
                #strip
                #to_tokenize = [[str(s).strip() for s in col] for col in to_tokenize]
                #Lowercase
                #token_features = self.tokenize(to_tokenize)

                output.update(token_features)


                features['input_ids'].append([token_features['input_ids'] + case_template * (max_segments - len(token_features['input_ids']))])
                features['attention_mask'].append(
                    [token_features['attention_mask'] + case_template * (max_segments - len(token_features['attention_mask']))])
                features['token_type_ids'].append(
                    [token_features['token_type_ids'] + case_template * (max_segments - len(token_features['token_type_ids']))])
            batch_out.append(features)
        return batch_out


    def get_config_dict(self):
        return {key: self.__dict__[key] for key in self.config_keys}

    def save(self, output_path: str):
        self.tokenizer.save_pretrained(output_path)
        self.encoder.save_pretrained(output_path)
        with open(os.path.join(output_path, 'hbert_config.json'), 'w') as fOut:
            json.dump(self.get_config_dict(), fOut)

        torch.save(self.state_dict(), os.path.join(output_path, 'pytorch_model.bin'))

        #self.seg_pos_embeddings.save_pretrained(output_path)
        #self.seg_encoder.save_state(output_path)
    @staticmethod
    def load(input_path: str):
        #Old classes used other config names than 'sentence_bert_config.json'
        for config_name in ['sentence_bert_config.json', 'hbert_config.json', 'sentence_distilbert_config.json', 'sentence_camembert_config.json', 'sentence_albert_config.json', 'sentence_xlm-roberta_config.json', 'sentence_xlnet_config.json']:
            sbert_config_path = os.path.join(input_path, config_name)
            if os.path.exists(sbert_config_path):
                break

        with open(sbert_config_path) as fIn:
            config = json.load(fIn)
        return HBT(model_name_or_path=input_path, **config)





