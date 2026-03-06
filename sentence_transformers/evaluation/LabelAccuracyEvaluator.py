from . import SentenceEvaluator
import torch
from torch.utils.data import DataLoader
import logging
from ..util import batch_to_device, batch_to_device_hbt
import os
import csv
from scipy.special import expit


logger = logging.getLogger(__name__)

class LabelAccuracyEvaluator(SentenceEvaluator):
    """
    Evaluate a model based on its accuracy on a labeled dataset

    This requires a model with LossFunction.SOFTMAX

    The results are written in a CSV. If a CSV already exists, then values are appended.
    """

    def __init__(self, dataloader: DataLoader, name: str = "",  dataset_split: str = 'validation', softmax_model = None, write_csv: bool = True):
        """
        Constructs an evaluator for the given dataset

        :param dataloader:
            the data for the evaluation
        """
        self.dataloader = dataloader
        self.name = name
        self.softmax_model = softmax_model
        self.dataset_split = dataset_split

        if name:
            name = "_"+name

        self.write_csv = write_csv
        self.csv_file = "accuracy_evaluation"+name+"_results.csv"
        self.csv_headers = ["epoch", "steps", "macro-f1", "micro-f1", "macro-f1-wb", "micro-f1-wb" "DataSet_Split"]

    def __call__(self, model, output_path: str = None, dataset_split: str = 'validation', epoch: int = -1, steps: int = -1) -> float:
        model.eval()
        total = 0
        correct = 0

        y_true_list, y_pred_list = [], []
        y_true_list_without_binary, y_pred_list_without_binary = [], []
        if epoch != -1:
            if steps == -1:
                out_txt = " after epoch {}:".format(epoch)
            else:
                out_txt = " in epoch {} after {} steps:".format(epoch, steps)
        else:
            out_txt = ":"

        logger.info("Evaluation on the "+self.name+" dataset"+out_txt)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dataloader.collate_fn = model.smart_batching_collate
        import numpy as np
        for step, batch in enumerate(self.dataloader):
            features, label_ids = batch
            features = features[0] # only single representation not pair


            label_ids = label_ids.view(-1,label_ids.shape[2])

            # Fix gold labels
            y_true = np.zeros((label_ids.shape[0], label_ids.shape[1] + 1), dtype=np.int32)
            y_true[:, :-1] = label_ids # -1 one coloumns less (4, 11) to (4, 11-1) (4,10)
            #y_true_without_binary = np.zeros((label_ids.shape[0], label_ids.shape[1]), dtype=np.int32)
            y_true_without_binary = label_ids.clone()
            # update extra column (100) for binary task true means no article volited False otherwise
            y_true[:, -1] = (np.sum(label_ids.to('cpu').numpy(), axis=1) == 0).astype('int32')  # true means no article volited False otherwise
            # Fix predictions
            #print (device)
            features = batch_to_device_hbt(features, device)

            #for idx in range(len(features)):
            #    features[idx] = batch_to_device_hbt(features[idx], model.device)
            y_true = torch.tensor(y_true)
            y_true = y_true.to(device)

            #y_true_without_binary = torch.tensor(y_true_without_binary)
            #y_true_without_binary = y_true_without_binary.to(device)

            label_ids = label_ids.to('cpu').numpy()
            self.softmax_model = self.softmax_model.to(device)
            with torch.no_grad():
                predictions = self.softmax_model(features)

                # Fix predictions
            #logits = predictions[0] if isinstance(predictions, tuple) else predictions
            logits = predictions['sentence_embedding_prediction'].to("cpu").numpy()
            preds = (expit(logits) > 0.5).astype('int32')
            y_pred = np.zeros((label_ids.shape[0], label_ids.shape[1] + 1), dtype=np.int32)
            y_pred[:, :-1] = preds
            y_pred[:, -1] = (np.sum(preds, axis=1) == 0).astype('int32')

            #y_pred_without_binary = np.zeros((label_ids.shape[0], label_ids.shape[1]), dtype=np.int32)
            y_pred_without_binary = preds
            #y_pred = y_pred.cpu().numpy()
            y_true = y_true.to('cpu').numpy()

            y_true_list.append(y_true)
            y_pred_list.append(y_pred)

            y_true_list_without_binary.append(y_true_without_binary)
            y_pred_list_without_binary.append(y_pred_without_binary)

        y_pred_list = np.concatenate(y_pred_list, axis=0)
        y_true_list = np.concatenate(y_true_list, axis=0)
        y_pred_list_without_binary = np.concatenate(y_pred_list_without_binary, axis=0)
        y_true_list_without_binary = np.concatenate(y_true_list_without_binary, axis=0)

        from sklearn.metrics import f1_score
        from sklearn.metrics import classification_report

        macro_f1 = f1_score(y_true=y_true_list, y_pred=y_pred_list, average='macro', zero_division=0)
        micro_f1 = f1_score(y_true=y_true_list, y_pred=y_pred_list, average='micro', zero_division=0)
        macro_f1_without_binary = f1_score(y_true=y_true_list_without_binary, y_pred=y_pred_list_without_binary, average='macro', zero_division=0)
        micro_f1_without_binary = f1_score(y_true=y_true_list_without_binary, y_pred=y_pred_list_without_binary, average='micro', zero_division=0)


        logger.info("macro_f1: {:.4f} \n".format(macro_f1))
        logger.info("micro_f1: {:.4f} \n".format(micro_f1))
        logger.info("macro_f1: {:.4f} \n".format(macro_f1_without_binary))
        logger.info("micro_f1: {:.4f} \n".format(micro_f1_without_binary))

        report_string = "---Multiclass Classification Score--- \n"
        report_string += classification_report(y_pred=y_pred_list, y_true=y_true_list)


        print(macro_f1)
        print(micro_f1)

        # write excel file

        if output_path is not None and self.write_csv:
            csv_path = os.path.join(output_path, self.csv_file)
            file_output_data = [epoch, steps, macro_f1, micro_f1, macro_f1_without_binary,micro_f1_without_binary, report_string]
            if not os.path.isfile(csv_path):
                with open(csv_path, newline='', mode="w", encoding="utf-8") as f:
                    writer = csv.writer(f)


                    writer.writerow(self.csv_headers)
                    writer.writerow(file_output_data)
            else:
                with open(csv_path, newline='', mode="a", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(file_output_data)

        return macro_f1

