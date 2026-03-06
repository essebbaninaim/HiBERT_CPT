from . import SentenceEvaluator
import torch
from torch.utils.data import DataLoader
import logging
import numpy as np
from tqdm import tqdm
from ..util import batch_to_device, batch_to_device_hbt
import os
import csv

class LabelAccuracyEvaluator_binary(SentenceEvaluator):
    """
    Evaluate a model based on its accuracy on a labeled dataset

    This requires a model with LossFunction.SOFTMAX

    The results are written in a CSV. If a CSV already exists, then values are appended.
    """

    def __init__(self, dataloader: DataLoader, name: str = "", softmax_model = None):
        """
        Constructs an evaluator for the given dataset

        :param dataloader:
            the data for the evaluation
        """
        self.dataloader = dataloader
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.name = name
        self.softmax_model = softmax_model
        #self.softmax_model.to(self.device)

        if name:
            name = "_"+name

        self.csv_file = "accuracy_evaluation"+name+"_results.csv"
        self.csv_headers = ["epoch", "steps", "accuracy", "Precision", "Recall", "F-Score", "Complete String"]

    def __call__(self, model, output_path: str = None, epoch: int = -1, steps: int = -1) -> float:
        from sklearn.metrics import classification_report, confusion_matrix
        from sklearn.metrics import precision_score
        from sklearn.metrics import recall_score
        from sklearn.metrics import f1_score
        model.eval()
        total = 0
        correct = 0

        if epoch != -1:
            if steps == -1:
                out_txt = " after epoch {}:".format(epoch)
            else:
                out_txt = " in epoch {} after {} steps:".format(epoch, steps)
        else:
            out_txt = ":"

        logging.info("Evaluation on the "+self.name+" dataset"+out_txt)
        self.dataloader.collate_fn = model.smart_batching_collate
        # Tracking variables
        list_predictions, list_true_labels = [], []
        for step, batch in enumerate(self.dataloader):
            features, label_ids = batch
            features = features[0]
            features = batch_to_device_hbt(features, self.device)

            with torch.no_grad():
                #_, prediction = self.softmax_model(features, labels=None) Change in code
                #_, prediction = self.softmax_model(features, labels = label_ids)


                predictions = self.softmax_model(features)

            #prediction = prediction[0]
            prediction = predictions['sentence_embedding_prediction'].to("cpu").numpy()

            #correct += torch.argmax(prediction, dim=1).eq(label_ids).sum().item()
            pred_flat = np.argmax(prediction, axis=1)
            total += pred_flat.size
            label_ids = label_ids.to('cpu').numpy()
            labels_flat = label_ids.flatten()
            correct += np.sum(pred_flat == labels_flat)
            list_predictions.append(pred_flat)
            list_true_labels.append(labels_flat)

        #correct += np.argmax(prediction, dim=1).eq(label_ids).sum().item()
        predictions = np.concatenate(list_predictions, axis=0)
        true_labels = np.concatenate(list_true_labels, axis=0)


        report_string = "---Multiclass Classification Score--- \n"
        report_string += classification_report(y_pred=predictions, y_true=true_labels)
        precision = precision_score(true_labels, predictions, average='micro')
        recall = recall_score(true_labels, predictions, average='micro')
        F1Score = f1_score(true_labels, predictions, average='micro')
        print(report_string)
        accuracy = correct/total

        logging.info("Accuracy: {:.4f} ({}/{})\n".format(accuracy, correct, total))

        if output_path is not None:
            csv_path = os.path.join(output_path, self.csv_file)
            if not os.path.isfile(csv_path):
                with open(csv_path, mode="w", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(self.csv_headers)
                    writer.writerow([epoch, steps, accuracy, precision, recall, F1Score, report_string])
            else:
                with open(csv_path, mode="a", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([epoch, steps, accuracy, precision, recall, F1Score, report_string])

        return accuracy