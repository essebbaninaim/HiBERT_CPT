import json
import csv

def get_labels():
    return {"001-139": 0, "140-239": 1, "240-279": 2, "280-289": 3, "290-319": 4,
            "320-389": 5, "390-459": 6, "460-519": 7, "520-579": 8, "580-629": 9,
            "630-679": 10, "680-709": 11, "710-739": 12, "740-759": 13, "760-779": 14,
            "780-799": 15, "800-999": 16, "V01-V91": 17, "E000-E999": 18
            }


# Write to CSV file
csv_train_file_path = 'MIMIC_train_file_summary.csv'  # Replace with the desired path for the CSV file
csv_valid_file_path = 'MIMIC_valid_file_summary.csv'
csv_test_file_path = 'MIMIC_test_file_summary.csv'
headers = ["summary_id", "text", "label", "string_label", "data_split"]
with open(csv_train_file_path, 'w', newline='') as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(headers)

with open(csv_valid_file_path, 'w', newline='') as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(headers)

with open(csv_test_file_path, 'w', newline='') as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(headers)


# Read JSON file
json_file_path = 'mimic_v2.jsonl'  # Replace with the path to your JSON file
#with open(json_file_path, 'r') as json_file:
#    data = json.load(json_file)

with open(json_file_path, encoding="utf-8") as f:
    for id_, row in enumerate(f):
        data = json.loads(row)
        if (data['data_type'] == 'train'):
            with open(csv_train_file_path, mode="a", encoding="utf-8") as file:
                writer = csv.writer(file)
                label_list = []
                for label in data['icd9_concepts']['level_1']:
                    label = get_labels()[label.strip()]
                    label_list.append(label)

                writer.writerow([data["summary_id"], data['text'],label_list, data['icd9_concepts']['level_1'], data['data_type']])
        elif (data['data_type'] == 'test'):
            with open(csv_test_file_path, mode="a", encoding="utf-8") as file:
                writer = csv.writer(file)
                label_list = []
                for label in data['icd9_concepts']['level_1']:
                    label = get_labels()[label.strip()]
                    label_list.append(label)

                writer.writerow(
                    [data["summary_id"], data['text'], label_list, data['icd9_concepts']['level_1'], data['data_type']])

    else:
            with open(csv_valid_file_path, mode="a", encoding="utf-8") as file:
                writer = csv.writer(file)
                label_list = []
                for label in data['icd9_concepts']['level_1']:
                    label = get_labels()[label.strip()]
                    label_list.append(label)

                writer.writerow(
                    [data["summary_id"], data['text'], label_list, data['icd9_concepts']['level_1'], data['data_type']])

# Assuming data is a list of dictionaries where each dictionary represents a row


