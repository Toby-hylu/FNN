from . import Standardizer
from . import identity
import numpy as np
import cv2
import os
import pandas as pd

''' ************************************************************************ '''
''' Define Image_PCA class ************************************************* '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class Image_PCA:                        # PCA of single channel
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    component_cnt: int =2              ,# - number of components 
    pre_std:       bool=False          ,# - whether to pre-standardize
    post_std:      bool=False          ,# - whether to post-standardize
  )                                    :# Returns: None
    self.component_cnt = component_cnt
    self.pre_standardizer = Standardizer() if pre_std else None
    self.post_standardizer = Standardizer() if post_std else None
    self.principal_components = None
    self.mean = None # to describe mean if pre_standardizer is None
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def fit(                              # fit from data
    self                               ,# Args: 
    X                                  ,# - data
  )                                    :# Returns: principal components of data
    # pre-standardization
    if self.pre_standardizer is not None:
      X = self.pre_standardizer.fit_transform(X)
    else:
      self.mean = np.mean(X, axis=0)
      X = X - self.mean

    # PCA
    covariances = np.cov(X, rowvar=False, ddof=0)
    eigenvalues, eigenvectors = np.linalg.eigh(covariances)
    self.principal_components = eigenvectors[:, -self.component_cnt:]
    X_PCA = np.dot(X, self.principal_components)

    # whether to post-standardize
    if self.post_standardizer is not None:
      X_PCA = self.post_standardizer.fit_transform(X_PCA)

    return X_PCA
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def transform(                        # transform data to PC
    self                               ,# Args: 
    X                                  ,# - data
  )                                    :# Returns: principal components of X
    # pre-standardization
    if self.pre_standardizer is not None:
      X = self.pre_standardizer.transform(X)
    else:
      X = X - self.mean

    # PCA
    X_PCA = np.dot(X, self.principal_components)

    # whether to post-standardize
    if self.post_standardizer is not None:
      X_PCA = self.post_standardizer.transform(X_PCA)

    return X_PCA
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
''' ************************************************************************ '''
''' Define Folder_RGB_PCA class ******************************************** '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class Folder_RGB_PCA:                   # PCA(PCA(R), PCA(G), PCA(B))
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    component_cnt: int =2              ,# - number of components 
    pre_std      : bool=False          ,# - whether to pre-standardize
    post_std     : bool=False          ,# - whether to post-standardize
    augmentations: list=None           ,# - list of augmentors
  )                                    :# Returns: None
    self.component_cnt = component_cnt
    self.PCA_R = Image_PCA(component_cnt, pre_std, post_std)
    self.PCA_G = Image_PCA(component_cnt, pre_std, post_std)
    self.PCA_B = Image_PCA(component_cnt, pre_std, post_std)
    self.PCA_X = Image_PCA(component_cnt, pre_std, post_std)
    self.augmentations = augmentations if augmentations is not None else [identity]
    self.is_fitting = False
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def image_list_RGB(                   # Separate RGB lists
    self                               ,# Args: 
    input_folder                       ,# - target folder
  )                                    :# Returns: list_R, list_G, list_B, labels
    # declarations
    list_R = []
    list_G = []
    list_B = []
    labels = []
    for label in os.listdir(input_folder):
      label_folder = os.path.join(input_folder, label)
      # skip those that are not folders
      if not os.path.isdir(label_folder):
        continue
      # go through all images
      for image_name in os.listdir(label_folder):
        # skip those that are not .png files
        if not image_name.endswith(".png"):
          continue
        image = cv2.imread(os.path.join(label_folder, image_name))
        # augement and separate the image to RGB channels
        for augmentation in self.augmentations:
          aug_array = augmentation(image)
          B, G, R = cv2.split(image)
          list_R.append(R.flatten())
          list_G.append(G.flatten())
          list_B.append(B.flatten())
          labels.append(label)
    return np.array(list_R), np.array(list_G), np.array(list_B), np.array(labels)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def fit(                              # fit and transform
    self                               ,# Args:  
    input_folder                       ,# - input folder
    output_name                        ,# - name of output csv
  )                                    :# Returns: None
    # set mode
    self.is_fitting = True

    # get R, G, B lists
    list_R, list_G, list_B, labels_assigned = self.image_list_RGB(input_folder)

    # fit pca respectively
    pca_R = self.PCA_R.fit(list_R)
    pca_G = self.PCA_G.fit(list_G)
    pca_B = self.PCA_B.fit(list_B)

    # combine 6d and fit pca again
    pca_X = np.hstack((pca_R, pca_G, pca_B))
    pca_X = self.PCA_X.fit(pca_X)

    # output as .csv file
    df = pd.DataFrame({"Label":labels_assigned, "PC1":pca_X[:,0], "PC2":pca_X[:,1]})
    df.to_csv(f"PCA_result_Data/{output_name}.csv", index=False)

    # set mode back
    self.is_fitting = False
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def transform(                        # transform data
    self                               ,# Args:  
    input_folder                       ,# - input folder
    output_name                        ,# - name of output csv
  )                                    :# Returns: None
    # set mode
    self.is_fitting = False

    # get R, G, B lists
    list_R, list_G, list_B, labels_assigned = self.image_list_RGB(input_folder)

    # transform pca respectively
    pca_R = self.PCA_R.transform(list_R)
    pca_G = self.PCA_G.transform(list_G)
    pca_B = self.PCA_B.transform(list_B)

    # combine 6d and transform
    pca_X = np.hstack((pca_R, pca_G, pca_B))
    pca_X = self.PCA_X.transform(pca_X)

    # output as .csv file
    df = pd.DataFrame({"Label":labels_assigned, "PC1":pca_X[:,0], "PC2":pca_X[:,1]})
    df.to_csv(f"PCA_result_Data/{output_name}.csv", index=False)
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #