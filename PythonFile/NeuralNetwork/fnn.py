from . import EtaScheduler
from . import Optimizer
from . import SGD
from . import ActivationFunction as Act
from . import Dropout as Drp
from . import Standardizer
from . import Layer
import numpy as np

''' ************************************************************************ '''
''' Define class FNN ******************************************************* '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
# a fully-customized FNN
class FNN:
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    input_std: bool=False              ,# - whether to standardize input
    eta_scheduler: EtaScheduler=None   ,# - learning rate schedule
    optimizer    : Optimizer=None      ,# - optimizer
    name         : str=None            ,# - name of FNN
  )                                    :# Returns: None
    # settings of FNN
    self.layer_list = []
    self.depth = 0
    self.input_std = input_std
    self.eta_scheduler = eta_scheduler if eta_scheduler is not None else EtaScheduler()
    self.optimizer = optimizer if optimizer is not None else SGD()
    self.name = name if name is not None else f"FNN_{self.optimizer.name}"

    # weights with biases packaged
    # self.weights = []
    self.is_initialized = False

    # whether to use input standardizer
    self.standardizer = Standardizer() if input_std else None

    # loss list
    self.loss = []

    # state
    self.is_training = True
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def add_layer(                        # add layer to the FNN
    self                               ,# Args:  
    neurons     : int                  ,# - number of neurons
    activation  : Act=None             ,# - activation function
    dropout_rate: float=None           ,# - drop out rate
    use_bn      : bool=False           ,# - whether to use batch normalization
  )                                    :# Returns: None
    self.layer_list.append(Layer(neurons, activation, dropout_rate, use_bn))
    self.depth += 1
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def param_initialization(             # initialize params
    self                               ,# Args: None
  )                                    :# Returns: None
    self.loss = []
    self.optimizer.clear_param()
    for i in range(self.depth-1):
      n_in = 1+self.layer_list[i].neurons
      n_out = self.layer_list[i+1].neurons
      self.optimizer.register_param((n_in, n_out))
    self.is_initialized = True
    # print("Parameters initialized succesfully")
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def __repr__(self):
    info = f"Architecure of {self.name} as follows: "
    info += f"\ndepth={self.depth}"
    info += f"\nLayer information: "
    for i in range(self.depth):
      info += f"\n  [{i}] {repr(self.layer_list[i])}"
    info += f"\nInput_Standardization={self.input_std}"
    info += f"\n{repr(self.optimizer)}"
    info += f"\n{repr(self.eta_scheduler)}"
    return info
  # ------------------------------------#-------------------------------------
  # ------------------------------------#------------------------------------- #
  def train(                            # training logic
    self                               ,# Args: 
    X                                  ,# - input data
    labels_assigned                    ,# - list of labels
    epochs: int=1000                   ,# - number of epochs
  )                                    :# Returns: None
    # set mode
    self.is_training = True
    self.loss = []

    # initialize weights
    if not self.is_initialized:
      self.param_initialization()

    # whether to standardize
    if self.standardizer is not None:
      X = self.standardizer.fit_transform(X)

    # loop epoch
    for i in range(epochs):
      # get learning rate
      eta = self.eta_scheduler(i)

      # weight update
      post_activations, pre_activations = self.forward(X)
      self.loss.append(self.cross_entrophy_loss(post_activations[-1], labels_assigned))
      self.backward(X, labels_assigned, post_activations, pre_activations, eta)
    return self.loss[-1]
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def predict(                          # predict from trained weights
    self                               ,# Args: 
    X                                  ,# - input data
  )                                    :# Returns: labels predicted
    # set mode
    self.is_training = False

    # whether to standardize
    if self.standardizer is not None:
      X = self.standardizer.transform(X)

    # predict labels
    post_activations, _ = self.forward(X)

    # get number of label types
    num_labels = post_activations[-1].shape[1]

    # get predictions
    labels_predicted = np.argmax(post_activations[-1], axis=1)

    # make predictions one-hot for comparison
    labels_predicted = np.eye(num_labels)[labels_predicted]

    # set mode back
    self.is_training = True

    return labels_predicted
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def forward(                          # forward propagation
    self                               ,# Args: 
    X                                  ,# - input data
  )                                    :# Returns: pre and post activation data
    # declare
    A = X
    post_activations = [A]
    pre_activations = []
    
    # propagate
    for i in range(1, self.depth):
      # calculate pre_activation
      A = np.hstack([A, np.ones((A.shape[0], 1))])
      # Z = np.dot(A, self.weights[i-1])
      Z = np.dot(A, self.optimizer.params[i-1].weights)

      # whether to batch normalization
      if self.layer_list[i].batch_normalization is not None:
        Z = self.layer_list[i].batch_normalization.forward(Z, self.is_training)

      pre_activations.append(Z)

      # do activation
      A = self.layer_list[i].activation(Z) if self.layer_list[i].activation else Z

      # whether to dropout
      if self.layer_list[i].dropout is not None:
        A = self.layer_list[i].dropout.forward(A, self.is_training)

      # store activation result
      post_activations.append(A)

    return post_activations, pre_activations
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def backward(                         # backward propagation
    self                               ,# Args: 
    X                                  ,# - input data
    labels_assigned                    ,# - assigned labels
    post_activations                   ,# - output of each layer
    pre_activations                    ,# - pre-activation linear transformed result
    eta                                ,# - learning rate
  )                                    :# Returns: None
    # propagate backward to update the weights of each layer

    # initialize
    data_size = labels_assigned.shape[0]

    # derivative of output layer: d = y_predicted - y_assigned
    dA = post_activations[-1] - labels_assigned

    # declare gradients
    # gradients = []

    # calculate gradients of hidden layers
    for i in range(self.depth-2, -1, -1):
      # get Z and W
      Z = pre_activations[i]
      # W = self.weights[i]
      W = self.optimizer.params[i].weights

      if i == self.depth-2:
        dZ = dA
      else:
        dZ = dA * self.layer_list[i+1].activation.derivative(Z)

      # drop out
      if self.layer_list[i+1].dropout is not None:
        dZ = self.layer_list[i+1].dropout.backward(dZ)

      # batch normalization
      if self.layer_list[i+1].batch_normalization is not None:
        dZ = self.layer_list[i+1].batch_normalization.backward(dZ)

      # calculate gradients
      A = np.hstack([post_activations[i], np.ones((post_activations[i].shape[0],1))])
      self.optimizer.params[i].grads = np.dot(A.T, dZ) / data_size

      # calculate dA
      dA = np.dot(dZ, W[:-1].T)

    # update weights
    self.optimizer.step(eta)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def cross_entrophy_loss(              # loss function
    self                               ,# Args: 
    labels_predicted                   ,# - predicted labels
    labels_assigned                    ,# - assigned labels
  )                                    :# - cross entropy loss
    # calculate cross entropy loss
    data_size = labels_assigned.shape[0]
    loss = -np.sum(labels_assigned * np.log(labels_predicted+1e-9)) / data_size
    return loss
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #