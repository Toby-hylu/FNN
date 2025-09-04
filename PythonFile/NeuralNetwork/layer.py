from . import Dropout
from . import BatchNorm
from . import ActivationFunction

''' ************************************************************************ '''
''' Define class layer ***************************************************** '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class Layer:                            # describe information of one single layer
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args:  
    neurons   : int                    ,# - number of neurons
    activation: ActivationFunction=None,# - activation function
    dropout_rate: float=None           ,# - drop out rate
    use_bn      : bool=False           ,# - whether to use batch normalization 
  )                                    :# Returns: None
    self.neurons = neurons
    self.activation = activation
    self.dropout = Dropout(dropout_rate) if dropout_rate is not None else None
    self.batch_normalization = BatchNorm(neurons) if use_bn else None
  # -------------------------------------------------------------------------- #
  # -------------------------------------------------------------------------- #
  def __repr__(self):
    info = f"Layer [neurons={self.neurons}"
    if self.activation is not None:
      info += f", activation={self.activation.name}"
    if self.batch_normalization is not None:
      info += f", batch_normalization=True"
    if self.dropout is not None:
      info += f", dropout={self.dropout.rate}"
    info += "]"
    return info
  # -------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------- #