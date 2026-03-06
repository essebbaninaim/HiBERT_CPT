from torch import nn
from transformers import AutoModel, AutoTokenizer, AutoConfig, T5Config, MT5Config
import json
from typing import List, Dict, Optional, Union, Tuple
import os
import torch


class HiTransformer(nn.Module):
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
                 tokenizer_args: Dict = {}, do_lower_case: bool = False, do_SSDE: bool = False, do_SimCSE: bool = False, hidden_size: [int] = 768,
                 tokenizer_name_or_path : str = None):
        super(HiTransformer, self).__init__()
        self.config_keys = ['max_seq_length', 'do_lower_case', 'max_segments', 'do_SSDE', 'do_SimCSE']
        self.do_lower_case = do_lower_case
        self.hidden_size = hidden_size
        self.do_SSDE = do_SSDE
        self.do_SimCSE = do_SimCSE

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
        # code for SDDE end
        for feat in features:
            outputs_ids.append(feat['input_ids'])
            outputs_att.append(feat['attention_mask'])
            if "token_type_ids" in feat:
                outputs_tok.append(feat['token_type_ids'])
        input_ids_reshape = torch.stack(outputs_ids)
        attention_mask_reshape = torch.stack(outputs_att)

        input_ids_reshape2 = input_ids_reshape.contiguous().view(-1, input_ids_reshape.size(-1))
        attention_mask_reshape2 = attention_mask_reshape.contiguous().view(-1, attention_mask_reshape.size(-1))



        # if condition for roberta updated on 10 Jan 2024 for Roberta
        if len(outputs_tok) > 0:
            token_type_ids_reshape = torch.stack(outputs_tok)
            token_type_ids_reshape2 = token_type_ids_reshape.contiguous().view(-1, token_type_ids_reshape.size(-1))
            encoder_outputs = self.auto_model(input_ids=input_ids_reshape2,
                                              attention_mask=attention_mask_reshape2,
                                              token_type_ids=token_type_ids_reshape2)[0]
        else:

            encoder_outputs = self.auto_model(input_ids=input_ids_reshape2,
                                              attention_mask=attention_mask_reshape2)[0]




        # Reshape back to (batch_size, n_segments, max_segment_length, output_size) --> (4, 64, 128, 768)
        packed_encoder_output = encoder_outputs.clone()

        # code for SDDE start
        if (features[0]['input_ids'].size(0) == 1):
            encoder_outputs = encoder_outputs.contiguous().view(input_ids_reshape.size(0), 1,
                                                                self.max_seq_length + 2,
                                                                self.hidden_size)
        else:
            encoder_outputs = encoder_outputs.contiguous().view(input_ids_reshape.size(0), self.max_segments - 1,
                                                                self.max_seq_length + 2,
                                                                self.hidden_size)


        encoder_outputs = encoder_outputs[:, :, 0]

        output_dict = {}

        output_dict.update({'sentence_embedding': encoder_outputs})
        output_dict.update({'packed_encoder_output': packed_encoder_output})
        output_dict.update({'outputs_att': outputs_att})

        output_dict.update({'input_ids_reshape': input_ids_reshape})
        output_dict.update({'attention_mask_reshape': attention_mask_reshape})
        #output_dict.update({'token_type_ids_reshape': token_type_ids_reshape})

        return output_dict

    def get_word_embedding_dimension(self) -> int:
        return self.auto_model.config.hidden_size

    def tokenize(self, texts: Union[List[str], List[Dict], List[Tuple[str, str]]]):
        """
        Tokenizes a text and maps tokens to token-ids
        """

        tokenizer = self.tokenizer

        padding = "max_length"


        batch_out = []
        batch_patch = []
        sentence_features = []


        if (self.do_SSDE == True):

            for text in texts:
                features = {'input_ids': [], 'attention_mask': [], 'token_type_ids': []}
                patch_features = {'input_ids': [], 'attention_mask': [], 'token_type_ids': []}
                token_features = tokenizer(text, add_special_tokens=False, padding=padding, max_length=self.max_segments * self.max_seq_length, truncation=True)
                len_token = tokenizer(text, add_special_tokens=False)
                doc_len = min(len(len_token['input_ids']), self.max_segments * self.max_seq_length)

                #doc_len = len(len_token['input_ids'])
                end_range = int(doc_len/ self.max_seq_length)
                #end_range = end_range - 1
                CLS = tokenizer.cls_token_id
                SEP = tokenizer.sep_token_id
                import random, math
                # How many real segments does this doc have? 
                num_real_segments = math.ceil(doc_len / self.max_seq_length) if doc_len > 0 else 1
                
                num_segments = min(self.max_segments, max(1, num_real_segments))
                
                random_id = random.randrange(0, num_segments)


                for i in range(self.max_segments):
                    #token_features = tokenizer(sen[i * self.max_seq_length : i +1 * self.max_seq_length], padding=padding, max_length=self.max_seq_length, truncation=True)

                    if i == random_id:
                        encoded_text = [CLS] + token_features['input_ids'][
                                               i * self.max_seq_length: (i + 1) * self.max_seq_length] + [SEP]
                        attention_mask = [1] + token_features['attention_mask'][
                                               i * self.max_seq_length: (i + 1) * self.max_seq_length] + [1]
                        if "token_type_ids" in token_features:
                            token_type_ids = [0] + token_features['token_type_ids'][i * self.max_seq_length: (i + 1) * self.max_seq_length] + [0]
                            patch_features['token_type_ids'].append([token_type_ids])

                        patch_features['input_ids'].append([encoded_text])
                        patch_features['attention_mask'].append([attention_mask])

                    else:
                        encoded_text = [CLS] + token_features['input_ids'][i * self.max_seq_length : (i+1) * self.max_seq_length] + [SEP]
                        attention_mask = [1] + token_features['attention_mask'] [i * self.max_seq_length : (i +1) * self.max_seq_length] + [1]
                        if "token_type_ids" in token_features:
                            token_type_ids = [0] + token_features['token_type_ids'][i * self.max_seq_length: (i + 1) * self.max_seq_length] + [0]
                            features['token_type_ids'].append([token_type_ids])
                        features['input_ids'].append([encoded_text])
                        features['attention_mask'].append([attention_mask])

                if len(features['token_type_ids']) == 0:
                    del features['token_type_ids']
                    del patch_features['token_type_ids']
                batch_out.append(features)
                batch_patch.append(patch_features)

            return batch_out, batch_patch
        elif (self.do_SimCSE == True):

            for text in texts:
                features = {'input_ids': [], 'attention_mask': [], 'token_type_ids': []}


                token_features = tokenizer(text, add_special_tokens=False, padding=padding,
                                           max_length=self.max_segments * self.max_seq_length, truncation=True)

                CLS = tokenizer.cls_token_id
                SEP = tokenizer.sep_token_id


                for i in range(self.max_segments):
                    encoded_text = [CLS] + token_features['input_ids'][
                                               i * self.max_seq_length: (i + 1) * self.max_seq_length] + [SEP]
                    attention_mask = [1] + token_features['attention_mask'][
                                               i * self.max_seq_length: (i + 1) * self.max_seq_length] + [1]

                    # if condition for roberta updated on 10 Jan 2024 for Roberta
                    if "token_type_ids" in token_features:
                        token_type_ids = [0] + token_features['token_type_ids'][
                                               i * self.max_seq_length: (i + 1) * self.max_seq_length] + [0]
                        features['token_type_ids'].append([token_type_ids])



                    features['input_ids'].append([encoded_text])
                    features['attention_mask'].append([attention_mask])

                if len(features['token_type_ids']) == 0:
                    del features['token_type_ids']
                batch_out.append(features)
            return batch_out, batch_out

        else:

            for text in texts:
                features = {'input_ids': [], 'attention_mask': [], 'token_type_ids': []}

                token_features = tokenizer(text, padding=padding,
                                           max_length=self.max_segments * self.max_seq_length, truncation=True)

                CLS = tokenizer.cls_token_id
                SEP = tokenizer.sep_token_id


                for i in range(self.max_segments):
                    encoded_text = [CLS] + token_features['input_ids'][
                                               i * self.max_seq_length: (i + 1) * self.max_seq_length] + [SEP]
                    attention_mask = [1] + token_features['attention_mask'][
                                               i * self.max_seq_length: (i + 1) * self.max_seq_length] + [1]

                    # if condition for roberta updated on 10 Jan 2024 for Roberta
                    if "token_type_ids" in token_features:
                        token_type_ids = [0] + token_features['token_type_ids'][
                                               i * self.max_seq_length: (i + 1) * self.max_seq_length] + [0]
                        features['token_type_ids'].append([token_type_ids])

                    features['input_ids'].append([encoded_text])
                    features['attention_mask'].append([attention_mask])
                    #features['token_type_ids'].append([token_type_ids])

                if len(features['token_type_ids']) == 0:
                    del features['token_type_ids']
                batch_out.append(features)
            return batch_out, []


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
        return Transformer_ILDC(model_name_or_path=input_path, **config)





