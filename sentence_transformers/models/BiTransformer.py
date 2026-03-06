from torch import nn
from transformers import AutoModel, AutoTokenizer, AutoConfig, T5Config, MT5Config
import json
from typing import List, Dict, Optional, Union, Tuple
import os
import torch


class BiTransformer(nn.Module):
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
                 model_args: Dict = {}, cache_dir: Optional[str] = None, max_segments: Optional[int] = None,
                 tokenizer_args: Dict = {}, do_lower_case: bool = False, hidden_size: [int] = 768,
                 tokenizer_name_or_path : str = None):
        super(BiTransformer, self).__init__()
        self.config_keys = ['max_seq_length', 'do_lower_case', 'max_segments']
        self.do_lower_case = do_lower_case
        self.hidden_size = hidden_size

        config = AutoConfig.from_pretrained(model_name_or_path, **model_args, cache_dir=cache_dir)
        self._load_model(model_name_or_path, config, cache_dir, **model_args)

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path if tokenizer_name_or_path is not None else model_name_or_path, cache_dir=cache_dir, **tokenizer_args)
        self.max_segments = max_segments
        #No max_seq_length set. Try to infer from model
        if max_seq_length is None:
            if hasattr(self.auto_model, "config") and hasattr(self.auto_model.config, "max_position_embeddings") and hasattr(self.tokenizer, "model_max_length"):
                max_seq_length = min(self.auto_model.config.max_position_embeddings, self.tokenizer.model_max_length)

        self.max_seq_length = max_seq_length

        if tokenizer_name_or_path is not None:
            self.auto_model.config.tokenizer_class = self.tokenizer.__class__.__name__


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

    def forward(self, features):
        """Returns token_embeddings, cls_token"""

        outputs_ids , outputs_att, outputs_tok  = [], [], []

        xl_input_ids, xl_attention_mask, xl_token_type_ids = [], [],  []
        #t5_input_ids , t5_attention_mask = [], []

        for feat in features:
            outputs_ids.append(feat['input_ids'])
            outputs_att.append(feat['attention_mask'])
            outputs_tok.append(feat['token_type_ids'])
            xl_input_ids.append(feat['xl_input_ids'])
            xl_attention_mask.append(feat['xl_attention_mask'])
            xl_token_type_ids.append(feat['xl_token_type_ids'])
            #t5_input_ids.append(feat['t5_input_ids'])
            #t5_attention_mask.append(feat['t5_attention_mask'])

        input_ids_reshape = torch.stack(outputs_ids)
        attention_mask_reshape = torch.stack(outputs_att)
        token_type_ids_reshape = torch.stack(outputs_tok)

        xl_input_ids = torch.stack(xl_input_ids)
        xl_attention_mask = torch.stack(xl_attention_mask)
        xl_token_type_ids = torch.stack(xl_token_type_ids)


        #input_ids_reshape = torch.stack((features[0]['input_ids'],
        #                                 features[1]['input_ids'],
        #                                 features[2]['input_ids'],
        #                                 features[3]['input_ids']), dim=0, )


        input_ids_reshape2 = input_ids_reshape.contiguous().view(-1, input_ids_reshape.size(-1))
        attention_mask_reshape2 = attention_mask_reshape.contiguous().view(-1, attention_mask_reshape.size(-1))
        token_type_ids_reshape2 = token_type_ids_reshape.contiguous().view(-1, token_type_ids_reshape.size(-1))


        encoder_outputs = self.auto_model(input_ids=input_ids_reshape2,
                                       attention_mask=attention_mask_reshape2,
                                       token_type_ids=token_type_ids_reshape2)[0]

        # Reshape back to (batch_size, n_segments, max_segment_length, output_size) --> (4, 64, 128, 768)
        packed_encoder_output = encoder_outputs.clone()
        encoder_outputs = encoder_outputs.contiguous().view(input_ids_reshape.size(0), self.max_segments,
                                                            self.max_seq_length,
                                                            self.hidden_size)

        # Gather CLS outputs per segment --> (4, 64, 768)
        encoder_outputs = encoder_outputs[:, :, 0]

        output_dict = {}

        output_dict.update({'xl_input_ids' : xl_input_ids})
        output_dict.update({'xl_attention_mask': xl_attention_mask})
        output_dict.update({'xl_token_type_ids': xl_token_type_ids})
        output_dict.update({'sentence_embedding_BERT': encoder_outputs})
        output_dict.update({'packed_encoder_output': packed_encoder_output})
        output_dict.update({'input_ids_reshape': input_ids_reshape})
        output_dict.update({'attention_mask_reshape': attention_mask_reshape})
        output_dict.update({'token_type_ids_reshape': token_type_ids_reshape})

        return output_dict

    def get_word_embedding_dimension(self) -> int:
        return self.auto_model.config.hidden_size

    def tokenize(self, texts: Union[List[str], List[Dict], List[Tuple[str, str]]]):
        """
        Tokenizes a text and maps tokens to token-ids
        """
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        xlNettokenizer = AutoTokenizer.from_pretrained("xlnet-base-cased")
        #t5tokenizer = AutoTokenizer.from_pretrained("t5-base")

        case_template = [[0] * self.max_seq_length]
        xl_case_template = [[5] * self.max_seq_length]
        xl_token_type_template = [[3] * self.max_seq_length]
        padding = "max_length"


        batch_out = []

        for text in texts:
            features = {'input_ids': [], 'attention_mask': [], 'token_type_ids': [],
                        'xl_input_ids': [], 'xl_attention_mask': [], 'xl_token_type_ids': []
                        #'t5_input_ids': [], 't5_attention_mask': []
                        }

            for cases in text:
                # to_tokenize = cases #[texts]
                token_features = tokenizer(cases, padding=padding, max_length=self.max_seq_length, truncation=True)

                xl_token_features = xlNettokenizer(cases, padding=padding, max_length=self.max_seq_length, truncation=True)

                #t5_token_features = t5tokenizer(cases, padding=padding, max_length=self.max_seq_length,truncation=True)
                # strip
                # to_tokenize = [[str(s).strip() for s in col] for col in to_tokenize]
                # Lowercase
                # token_features = self.tokenize(to_tokenize)


                features['input_ids'].append(
                    [token_features['input_ids'] + case_template * (self.max_segments - len(token_features['input_ids']))])
                features['attention_mask'].append(
                    [token_features['attention_mask'] + case_template * (
                                self.max_segments - len(token_features['attention_mask']))])
                features['token_type_ids'].append(
                    [token_features['token_type_ids'] + case_template * (
                                self.max_segments - len(token_features['token_type_ids']))])

                # xlNet tokenizer

                features['xl_input_ids'].append(
                    [xl_token_features['input_ids'] + xl_case_template * (
                                self.max_segments - len(xl_token_features['input_ids']))])
                features['xl_attention_mask'].append(
                    [xl_token_features['attention_mask'] + case_template * (
                            self.max_segments - len(xl_token_features['attention_mask']))])
                features['xl_token_type_ids'].append(
                    [xl_token_features['token_type_ids'] + xl_token_type_template * (
                            self.max_segments - len(xl_token_features['token_type_ids']))])

                # t5 tokenizer

                #features['t5_input_ids'].append([t5_token_features['input_ids'] + case_template * (self.max_segments - len(t5_token_features['input_ids']))])
                #features['t5_attention_mask'].append([t5_token_features['attention_mask'] + case_template * (self.max_segments - len(t5_token_features['attention_mask']))])

            batch_out.append(features)
        return batch_out


    def get_config_dict(self):
        return {key: self.__dict__[key] for key in self.config_keys}

    def save(self, output_path: str):
        self.auto_model.save_pretrained(output_path)
        self.tokenizer.save_pretrained(output_path)

        with open(os.path.join(output_path, 'sentence_bert_config.json'), 'w') as fOut:
            json.dump(self.get_config_dict(), fOut, indent=2)

    @staticmethod
    def load(input_path: str):
        #Old classes used other config names than 'sentence_bert_config.json'
        for config_name in ['sentence_bert_config.json', 'sentence_roberta_config.json', 'sentence_distilbert_config.json', 'sentence_camembert_config.json', 'sentence_albert_config.json', 'sentence_xlm-roberta_config.json', 'sentence_xlnet_config.json']:
            sbert_config_path = os.path.join(input_path, config_name)
            if os.path.exists(sbert_config_path):
                break

        with open(sbert_config_path) as fIn:
            config = json.load(fIn)
        return BiTransformer(model_name_or_path=input_path, **config)





