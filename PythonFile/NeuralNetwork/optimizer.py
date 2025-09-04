import copy
import numpy as np

''' ************************************************************************ '''
''' Define class ParamBlock ************************************************ '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class ParamBlock:                       # Stores weights, grads and states
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    shape                              ,# - shape of the params
  )                                    :# Returns: None
    self.weights = np.zeros(shape)
    self.grads = np.zeros_like(self.weights)
    self.states = {}
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  @ classmethod
  def from_existing(                    # from an existing block
    cls                                ,# Args: 
    new_weights                        ,# - new weights
    new_grads =None                    ,# - new grads
    new_states=None                    ,# - param states
  ):
    block = cls(new_weights.shape)
    block.weights = new_weights
    block.grads = new_grads if new_grads is not None else np.zeros_like(new_weights)
    block.states = new_states or {}
    return block
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def regularize(                       # L1 and L2 regularize
    self                               ,# Args: 
    l1_lambda                          ,# - lambda of L1
    l2_lambda                          ,# - lambda of L2
  )                                    :# Returns: None
    if l2_lambda:
      self.grads += l2_lambda * self.weights
    if l1_lambda:
      self.grads += l1_lambda * np.sign(self.weights)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def __deepcopy__(                     # Avoid unexpected behaviors
    self                               ,# Args: 
    memo                               ,# - memorized
  )                                    :# Returns: new ParamBlock
    ww = copy.deepcopy(self.weights, memo)
    gg = copy.deepcopy(self.grads, memo)
    ss = copy.deepcopy(self.states, memo)
    return ParamBlock.from_existing(ww, gg, ss)
  # ------------------------------------#------------------------------------- #
# ---------------------------------------------------------------------------- #
''' ************************************************************************ '''
''' Define class Optimizer ************************************************* '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class Optimizer:                        # interface of Optimizer
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    init_func: callable=np.random.randn,# - initialize the param block
    l1_lambda: float=0.0               ,# - L1 regularization
    l2_lambda: float=0.0               ,# - L2 regularization
    init_scalar: float=0.01            ,# - to adjust initial weight   
    name       : str=None              ,# - name of the optimizer
  )                                    :# Returns: None
    self.init_func = init_func
    self.init_scalar = init_scalar
    self.params = []
    self.l1_lambda = l1_lambda
    self.l2_lambda = l2_lambda
    self.name = name if name is not None else "Anonymous Optimizer"
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def register_param(                   # parameter register
    self                               ,# Args: 
    shape                              ,# - shape of parameters
  )                                    :# Returns: param block
    block = ParamBlock(shape)
    block.weights = self.init_func(*shape) * self.init_scalar
    self.params.append(block)
    self._init_state(block)
    return block
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def clear_param(                      # clear all parameters
    self                               ,# Args: None
  )                                    :# Returns: None
    self.params = []
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def get_params_clone(                 # copy all parameters
    self                               ,# Args: None
  )                                    :# Returns: cloned block
    return [copy.deepcopy(block) for block in self.params]
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def set_params_clone(                 # set param block from cloning another
    self                               ,# Args: 
    params_clone                       ,# - parameters to be cloned
  )                                    :# Returns: None
    self.params = copy.deepcopy(params_clone)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _init_state(                      # initialize the states
    self                               ,# Args: 
    block                              ,# - block
  )                                    :# This must be implemented by children
    # implemented by children
    raise NotImplementedError
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def step(                             # move up
    self                               ,# Args:
    eta                                ,# - learning rate
  )                                    :# This must be implemented by children
    # implemented by children
    raise NotImplementedError
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def __repr__(self):
    info = f"  Regularization information: "
    info += f"\n    l1_lambda: {self.l1_lambda}"
    info += f"\n    l2_lambda: {self.l2_lambda}"
    info += f"\n    init_scalar: {self.init_scalar}"
    return info
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
''' ************************************************************************ '''
''' Define class SGD ******************************************************* '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class SGD(Optimizer):
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    init_func=np.random.randn          ,# - random initialization
    l1_lambda: float=0.0               ,# - L1
    l2_lambda: float=0.0               ,# - L2
    init_scalar: float=0.01            ,# - scaler
  )                                    :# Returns: None
    super().__init__(init_func, l1_lambda, l2_lambda, init_scalar, 'SGD')
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _init_state(                      # initialize states
    self                               ,# Args: 
    block                              ,# - param block
  )                                    :# Returns: None
    pass                                # SGD does not have initial states
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def step(                             # move up
    self                               ,# Args:
    eta                                ,# - learning rate
  )                                    :# Returns: None
    for block in self.params:
      block.regularize(self.l1_lambda, self.l2_lambda)
      block.weights -= eta * block.grads
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def __repr__(self):
    info = f"Optimizer Type: SGD"
    info += f"\n{super().__repr__()}"
    return info
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
''' ************************************************************************ '''
''' Define class Adam ****************************************************** '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class Adam(Optimizer):
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    init_func=np.random.randn          ,# - random initialization
    l1_lambda: float=0.0               ,# - L1
    l2_lambda: float=0.0               ,# - L2
    init_scalar: float=0.01            ,# - scaler
    beta1      : float=0.9             ,# - beta-1
    beta2      : float=0.999           ,# - beta-2
    epsilon    : float=1e-8            ,# - avoid div0
  )                                    :# Returns: None
    super().__init__(init_func, l1_lambda, l2_lambda, init_scalar, 'Adam')
    self.beta1 = beta1
    self.beta2 = beta2
    self.epsilon = epsilon
    self.t = 0
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _init_state(                      # initialize states
    self                               ,# Args: 
    block                              ,# - param block
  )                                    :# Returns: None
    block.states['m'] = np.zeros_like(block.weights)
    block.states['v'] = np.zeros_like(block.weights)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def step(                             # move up
    self                               ,# Args:
    eta                                ,# - learning rate
  )                                    :# Returns: None
    self.t += 1
    for block in self.params:
      m = block.states['m']
      v = block.states['v']
      block.regularize(self.l1_lambda, self.l2_lambda)
      g = block.grads

      m[:] = self.beta1 * m + (1 - self.beta1) * g
      v[:] = self.beta2 * v + (1 - self.beta2) * (g ** 2)

      m_hat = m / (1 - self.beta1 ** self.t)
      v_hat = v / (1 - self.beta2 ** self.t)

      block.weights -= eta * m_hat / (np.sqrt(v_hat) + self.epsilon)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def __repr__(self):
    info = f"Optimizer Type: Adam"
    info += f"\n  Parameter List: "
    info += f"\n    beta1 = {self.beta1}"
    info += f"\n    beta2 = {self.beta2}"
    info += f"\n    epsilon = {self.epsilon}"
    info += f"\n{super().__repr__()}"
    return info
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
''' ************************************************************************ '''
''' Define class Momentum ************************************************** '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class Momentum(Optimizer):
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    init_func=np.random.randn          ,# - random initialization
    l1_lambda: float=0.0               ,# - L1
    l2_lambda: float=0.0               ,# - L2
    init_scalar: float=0.01            ,# - scaler
    gamma      : float=0.9             ,# - gamma
  )                                    :# Returns: None
    super().__init__(init_func, l1_lambda, l2_lambda, init_scalar, 'Momentum')
    self.gamma = gamma
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _init_state(                      # initialize states
    self                               ,# Args: 
    block                              ,# - param block
  )                                    :# Returns: None
    block.states['v'] = np.zeros_like(block.weights)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def step(                             # move up
    self                               ,# Args:
    eta                                ,# - learning rate
  )                                    :# Returns: None
    for block in self.params:
      block.regularize(self.l1_lambda, self.l2_lambda)
      block.states['v'] = self.gamma * block.states['v'] + block.grads
      block.weights -= eta * block.states['v']
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #