import json
import os
import numpy as np
import random
from sklearn.model_selection import train_test_split
# from utils.language_utils import word_to_indices, letter_to_index


random.seed(1)
np.random.seed(1)
data_path_train = "utils/LEAF/data/shakespeare/data/train/all_data_niid_2_keep_0_train_9.json"
data_path_test = "utils/LEAF/data/shakespeare/data/test/all_data_niid_2_keep_0_test_9.json"
dir_path = "Shakespeare/"

# https://github.com/TalwalkarLab/leaf/blob/master/models/shakespeare/stacked_lstm.py#L40
def process_x(raw_x_batch):
    x_batch = [word_to_indices(word) for word in raw_x_batch]
    x_batch = np.array(x_batch)
    return x_batch

def process_y(raw_y_batch):
    y_batch = [letter_to_index(c) for c in raw_y_batch]
    y_batch = np.array(y_batch)
    return y_batch

# Allocate data to users
def generate_dataset(dir_path):
    train_path = dir_path + "train/"
    test_path = dir_path + "test/"
    
    dir_path = os.path.dirname(train_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    dir_path = os.path.dirname(test_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    with open(data_path_train) as f:
        raw_train_data = json.load(f)
    with open(data_path_test) as f:
        raw_test_data = json.load(f)

    train_data_ = []
    train_data_len = []
    test_data_ = []

    for k, v in raw_train_data['user_data'].items():
        train_data_.append({'x': process_x(v['x']), 'y': process_y(v['y'])})
        train_data_len.append(len(train_data_[-1]['x']))
    for k, v in raw_test_data['user_data'].items():
        test_data_.append({'x': process_x(v['x']), 'y': process_y(v['y'])})

    train_data = []
    test_data = []

    inds = sorted(range(len(train_data_len)), key=lambda k: train_data_len[k])
    for ind in inds:
        train_data.append(train_data_[ind])
        test_data.append(test_data_[ind])
        
    print("Number of clients:", len(train_data))
    print("Saving to disk.\n")

    for idx, train_dict in enumerate(train_data):
        with open(train_path + str(idx) + '.npz', 'wb') as f:
            np.savez_compressed(f, data=train_dict)
    for idx, test_dict in enumerate(test_data):
        with open(test_path + str(idx) + '.npz', 'wb') as f:
            np.savez_compressed(f, data=test_dict)

    print("Finish generating dataset.\n")

def split_train_val():
    original_folder = "../../data/Shakespeare_np/train"
    train_folder = "/fast/rjin02/TEFF/data/Shakespeare_np_temp/train"
    validation_folder = "/fast/rjin02/TEFF/data/Shakespeare_np_temp/validation"

    # Create validation folder if it doesn't exist
    os.makedirs(train_folder, exist_ok=True)
    os.makedirs(validation_folder, exist_ok=True)

    # Get list of train files
    train_files = sorted([f for f in os.listdir(original_folder) if f.endswith(".npz")])

    # Split and save each file
    for train_file in train_files:
        # Load data from train file
        file_path = os.path.join(original_folder, train_file)
        data = np.load(file_path, allow_pickle=True)
        
        # Extract `x` and `y`
        x = data['data'].item().get('x')
        y = data['data'].item().get('y')
        
        # Split data into train and validation subsets
        x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2, random_state=42)
        
        # Save validation set
        train_file_path = os.path.join(train_folder, train_file)
        val_file_path = os.path.join(validation_folder, train_file)
        np.savez(train_file_path, data={'x': x_train, 'y': y_train})
        np.savez(val_file_path, data={'x': x_val, 'y': y_val})
        
        print(f"Saved validation data to {val_file_path}")

    print("Validation set generation completed.")
    

if __name__ == "__main__":
    # generate_dataset(dir_path)
    split_train_val()