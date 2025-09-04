import numpy as np

''' ************************************************************************ '''
''' Define standardizer class ********************************************** '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class Standardizer:
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    epsilon=1e-8                       ,# - epsilon to avoid div0
  )                                    :# Returns: None
    self.mean = None
    self.std = None
    self.epsilon = epsilon
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def fit(                              # fit from data
    self                               ,# Args:  
    X                                  ,# - data
  )                                    :# Returns: None
    self.mean = np.mean(X, axis=0)
    self.std = np.std(X, axis=0)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def transform(                        # standardize the data
    self                               ,# Args:  
    X                                  ,# - original data
  )                                    :# Returns: standardized data
    return (X - self.mean) / (self.std + self.epsilon)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def fit_transform(                    # fit from data and standardize it
    self                               ,# Args:  
    X                                  ,# - data
  )                                    :# Returns: standardized data
    self.fit(X)
    return self.transform(X)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def inverse_transform(                # transform standardized data to original
    self                               ,# Args:
    X                                  ,# - data
  )                                    :# Returns: de-standardized data
    return X * (self.std + self.epsilon) + self.mean
  # -------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------- #