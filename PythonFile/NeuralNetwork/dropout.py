import numpy as np

''' ************************************************************************ '''
''' Define class dropout *************************************************** '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class Dropout:                          # describe behavior of drop-out
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    rate: float=0.2                    ,# - drop out rate
  )                                    :# Returns: None
    self.rate = rate
    self.mask = None
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def forward(                          # for forward propagation
    self                               ,# Args: 
    A                                  ,# - data 
    is_training: bool = True           ,# - whether in training mode
  )                                    :# Returns: data after dropout
    if is_training:
      self.mask = (np.random.rand(*A.shape) > self.rate) / (1 - self.rate)
      return A * self.mask
    else:
      return A * (1 - self.rate)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def backward(                         # for backward propagation
    self                               ,# Args: 
    dA                                 ,# - derivative of loss
  )                                    :# Returns: data after dropout
    return ( dA * self.mask ) / (1 - self.rate) if self.mask is not None else dA
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #