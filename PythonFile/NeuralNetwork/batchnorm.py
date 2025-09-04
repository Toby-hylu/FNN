import numpy as np

''' ************************************************************************ '''
''' Define class BatchNorm ************************************************* '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class BatchNorm:                        # batch normalization
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args:
    size         : int                 ,# - size of batch
    momentum     : float=0.9           ,# - momentum
    epsilon      : float=1e-5          ,# - epsilon
    learning_rate: float=0.01          ,# - learning rate
  )                                    :# Returns: None
    # parameters fixed
    self.size = size
    self.momentum = momentum
    self.epsilon = epsilon
    self.learning_rate = learning_rate

    # parameters trained
    self.gamma = np.ones(size)
    self.beta = np.zeros(size)

    # running average for predictions
    self.running_mean = np.zeros(size)
    self.running_var = np.ones(size)

    # middle variants for training
    self.cache = []
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def forward(                          # for forward propagation
    self                               ,# Args:  
    Z                                  ,# - data
    is_training: bool=True             ,# - whether in training mode
  )                                    :# Returns: data after batch normalization
    normalized = None
    if is_training:
      batch_mean = np.mean(Z, axis=0)
      batch_var = np.var(Z, axis=0)
      normalized = (Z - batch_mean) / np.sqrt(batch_var + self.epsilon)

      # store information for backward
      self.cache = [Z, batch_mean, batch_var, normalized]

      # update running parameters
      self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * batch_mean
      self.running_var = self.momentum * self.running_var + (1 - self.momentum) * batch_var
    else:
      normalized = (Z - self.running_mean) / np.sqrt(self.running_var + self.epsilon)
    return self.gamma * normalized + self.beta
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def backward(                         # for backward propagation
    self                               ,# Args:  
    dZ                                 ,# - derivative of loss
  )                                    :# Returns: data after batch normalization
    # get information from forward
    Z, batch_mean, batch_var, normalized = self.cache
    m = Z.shape[0]

    # calculate inverse of standard
    inv_std = 1.0 / np.sqrt(batch_var + self.epsilon)

    # calculate d-variants
    d_normalized = dZ * self.gamma
    d_var = np.sum(d_normalized * (Z - batch_mean) * -0.5 * inv_std**3, axis=0)
    d_mean = np.sum(d_normalized * -1 * inv_std, axis=0) + d_var * np.mean(-2 * (Z - batch_mean), axis=0)
    dA = d_normalized * inv_std + d_var * 2 * (Z - batch_mean) / m + d_mean / m

    # calculate d-parameters
    d_gamma = np.sum(dZ * normalized, axis=0)
    d_beta = np.sum(dZ, axis=0)

    # update parameters
    self.gamma -= self.learning_rate * d_gamma
    self.beta -= self.learning_rate * d_beta
    return dA
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def reset_learning_rate(self, learning_rate):
    self.learning_rate = learning_rate
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #