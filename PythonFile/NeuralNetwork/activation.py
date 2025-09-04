import numpy as np

''' ************************************************************************ '''
''' Define math functions and function facotories ************************** '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
def _sigmoid_func(Z):                   # 1 / (1 + exp(-Z))
  return 1 / (1 + np.exp(-Z))
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def _sigmoid_deriv(Z):                  # sigmoid(Z) * (1 - sigmoid(Z))
  return sigmoid(Z) * (1 - sigmoid(Z))
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def _softmax_func(Z):                   # exp(Z) / sum(exp(Z))
  exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
  return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
# --------------------------------------#------------------------------------- #
''' ************************************************************************ '''
''' Define Activation Functions ******************************************** '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class ActivationFunction:
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer: 
    self                               ,# Args:  
    func : callable                    ,# - activation function
    deriv: callable=None               ,# - derivative of activation function
    name : str=None                    ,# - name of activation function
  )                                    :# Returns: None
    self.func = func
    self.deriv = deriv
    self.name = name if name is not None else "Unnamed"
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def __call__(self, Z):
    return self.func(Z)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def derivative(self, Z):
    return self.deriv(Z)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def __repr__(self):
    return f"Activation Function: {self.name}"
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
''' ************************************************************************ '''
''' Define Function Factories ********************************************** '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
def make_relu(leaky_slope=0.0, upper_bound=None):
  # name settings
  name = "ReLU"
  if leaky_slope > 0:
    name = f"LeakyReLU_{leaky_slope}"
  if upper_bound is not None:
    name += f"_{upper_bound}"
  # func descriptions
  def func(Z):
    y = np.where(Z > 0, Z, leaky_slope * Z)
    if upper_bound is not None:
      y = np.minimum(y, upper_bound)
    return y
  def deriv(Z):
    dy = np.where(Z > 0, 1, leaky_slope)
    if upper_bound is not None:
      dy = np.where(Z > upper_bound, 0, dy)
    return dy
  return ActivationFunction(func, deriv, name)
# ---------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------- #
def make_swish(beta=1.0):
  # name settings
  name = f"swish_{beta}"
  # func descriptions
  def func(Z):
    return Z * sigmoid(beta * Z)
  def deriv(Z):
    s = sigmoid(beta * Z)
    return s + beta * Z * s * (1-s)
  return ActivationFunction(func, deriv, name)
# ---------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------- #
def make_elu(alpha=1.0):
  # name settings
  name = f"ELU_{alpha}"
  # func descriptions
  def func(Z):
    return np.where(Z > 0, Z, alpha * (np.exp(Z) - 1))
  def deriv(Z):
    return np.where(Z > 0, 1, alpha + func(Z))
  return ActivationFunction(func, deriv, name)
# ---------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------- #
''' ************************************************************************ '''
''' Basic Activation Functions ********************************************* '''
''' ************************************************************************ '''
ReLU = make_relu()
leakyReLU = make_relu(0.01)
swish = make_swish()
ELU = make_elu()
sigmoid = ActivationFunction(_sigmoid_func, _sigmoid_deriv, "sigmoid")
softmax = ActivationFunction(_softmax_func, None, "softmax")