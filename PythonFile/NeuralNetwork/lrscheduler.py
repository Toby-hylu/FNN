import numpy as np

''' ************************************************************************ '''
''' Function Factories ***************************************************** '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
def make_constant(constant=1.0):
  def func(epoch, local_epochs):
    return constant
  func.__name__ = f"constant_{constant}"
  return func
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def make_lin_warmup():
  def func(epoch, local_epochs):
    return epoch / local_epochs
  func.__name__ = "linear_warmup"
  return func
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def make_cos_decay():
  def func(epoch, local_epochs):
    return 0.5 * (1 + np.cos(np.pi * epoch / local_epochs))
  func.__name__ = "cosine_decay"
  return func
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def make_exp_decay(gamma=0.1):
  def func(epoch, local_epochs):
    return gamma ** (epoch / local_epochs)
  func.__name__ = f"exp{gamma}_decay"
  return func
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def make_pwr_decay(gamma=2.0):
  def func(epoch, local_epochs):
    return (1 - epoch/local_epochs) ** gamma
  func.__name__ = f"power{gamma}_decay"
  return func
# --------------------------------------#------------------------------------- #
''' ************************************************************************ '''
''' Define class Scheduler ************************************************* '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class EtaPiece:                         # describe learning rate scheduler piece
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    func         : callable=None       ,# - functions defined above
    duration_hint: float=1.0           ,# - hint of duration
    base_eta     : float=None          ,# - base learning rate
    name         : str=None            ,# - name of the scheduler piece
  )                                    :# Returns: None
    # func must accept two variants: current_epoch and local_epochs
    self.func = func if func is not None else make_constant()
    self.duration_hint = duration_hint
    self.base_eta = base_eta if base_eta is not None else 0.01
    self.name = name if name is not None else func.__name__
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def __repr__(self):
    return f"Learning Rate Piece: {self.name} @ base_eta {self.base_eta}"
  # ------------------------------------#------------------------------------- #
  def __call__(self, epoch, local_epochs):
    return self.base_eta * self.func(epoch, local_epochs)
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class EtaScheduler:                     # describe information of EtaScheduler
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    min_epoch=10                       ,# - minimum epoch of scheduler piece
  )                                    :# Returns: None
    self.min_epoch = min_epoch
    self.eta_pieces = []
    self.epoch_ratios = []
    self.epoch_ranges = []
    self._ratio_Arranged = False
    self._epoch_Arranged = False
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def add_piece(                        # Add an eta piece
    self                               ,# Args: 
    func         : callable=None       ,# - functions defined above
    duration_hint: float   =1.0        ,# - hint of duration of piece (not normalized)
    base_eta     : float   =0.01       ,# - base learning rate
    name         : str     =None       ,# - name of the piece
  )                                    :# Returns: None
    self.eta_pieces.append(EtaPiece(func, duration_hint, base_eta, name))
    self._ratio_Arranged = False
    self._epoch_Arranged = False
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def arrange_ratio(                    # epoch schedule arrangement
    self                               ,# Args: None
  )                                    :# Returns: None
    # if this function is called, then clear all ratio settings
    self.epoch_ratios = []
    # if stage is [], then generate a constant piece with base_eta 0.01
    if self.eta_pieces == []:
      self.eta_pieces.append(EtaPiece(name="constant"))
    # calculate epoch ratios from hints
    total_hints = sum([piece.duration_hint for piece in self.eta_pieces])
    for piece in self.eta_pieces:
      self.epoch_ratios.append(piece.duration_hint / total_hints)
    self._ratio_Arranged = True
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def arrange_epoch(                    # scheduling according to ratio
    self                               ,# Args: 
    epochs                             ,# - total epochs
  )                                    :# Returns: None
    # This function can only be called after ratio is arranged
    if not self._ratio_Arranged:
      self.arrange_ratio()
    # clear epoch ranges
    self.epoch_ranges = []
    # calculate epoch ranges
    epoch_start = 0
    for i, ratio in enumerate(self.epoch_ratios):
      if i == len(self.epoch_ratios) - 1:
        # the last epoch range
        epoch_end = epochs
      else:
        # avoid funcs without any range
        epoch_end = max(self.min_epoch, int(epoch_start + epochs * ratio))
        # avoid overflow
        epoch_end = min(epochs, epoch_end)
      self.epoch_ranges.append((epoch_start, epoch_end))
      epoch_start = epoch_end
    self._epoch_Arranged = True
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def __call__(                         # get the learning rate of current epoch
    self                               ,# Args:
    epochs                             ,# - current epoch
  )                                    :# Returns: learning rate
    if not self._epoch_Arranged:
      self.arrange_epoch(epochs)
    # find the epoch range of the current epoch
    for epoch_range, eta_piece in zip(self.epoch_ranges, self.eta_pieces):
      if epoch_range[0] <= epochs < epoch_range[1]:
        return eta_piece(epoch-epoch_range[0], epoch_range[1]-epoch_range[0])
    # if overflow, then extend the range of the last function
    return self.eta_pieces[-1](epochs, 1)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def __repr__(                         # representation
    self                               ,# Args: None
  )                                    :# Returns: None
    if not self._ratio_Arranged:
      self.arrange_ratio()
    info = f"Learning Rate Scheduler: "
    for i, (piece, ratio) in enumerate(zip(self.eta_pieces, self.epoch_ratios)):
      info += f"\n  [{i}] {repr(piece)}"
      info += f" with ratio {ratio}"
    return info
  # -------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------- #