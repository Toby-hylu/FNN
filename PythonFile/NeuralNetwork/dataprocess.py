import pandas as pd
import numpy as np

''' ************************************************************************ '''
''' Define class DataProcess *********************************************** '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class DataProcess:
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args:
    file_path   :str                   ,# - path of data
    label_column:str="Label"           ,# - column name of labels
  )                                    :# Returns: None
    self.file_path = file_path
    self.label_column = label_column
    self.label_to_index = {}
    self.index_to_label = {}
    self.data = None
    self.labels_encoded = None
    self.load_data()
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def load_data(                        # load the data
    self                               ,# Args: None
  )                                    :# Returns: None
    # load data from csv file
    data = pd.read_csv(self.file_path)

    # separate labels unencoded and features
    self.labels = data[self.label_column].values
    self.data = data.drop(self.label_column, axis=1).values

    # dictionary for labels and index
    unique_labels = np.unique(self.labels)
    self.label_to_index = {label: i for i, label in enumerate(unique_labels)}
    self.index_to_label = {i: label for label, i in self.label_to_index.items()}

    # encode as one-hot
    self.labels_encoded = self.encode_labels(self.labels)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def get_data(                         # get data w/o labels and encoded labels
    self                               ,# Args: None
  )                                    :# Returns: None
    return self.data, self.labels_encoded
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def encode_labels(                    # encode the labels
    self                               ,# Args: 
    labels                             ,# - list of labels unencoded
  )                                    :# Returns: list of labels encoded
    # encode labels as one-hot
    labels_encoded = np.zeros((len(labels), len(self.label_to_index)))
    for i, label in enumerate(labels):
      labels_encoded[i, self.label_to_index[label]] = 1
    return labels_encoded
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def decode_labels(                    # decode the labels
    self                               ,# Args:
    labels_encoded                     ,# - list of labels encoded
  )                                    :# Returns: list of labels decoded
    return np.array([self.index_to_label[idx] for idx in np.argmax(labels_encoded, axis=1)])
  # -------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------- #