from . import DataProcess
from . import FNN
import numpy as np
import matplotlib.pyplot as plt

''' ************************************************************************ '''
''' Define Class Analyzer ************************************************** '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class Analyzer:                         # analyze models from various aspects
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer                 
    self                               ,# Args: 
    model_list                         ,# - models to be analyzed
    dataset_train                      ,# - training set
    dataset_test                       ,# - test set
    epochs=100                         ,# - training epochs
  )                                    :# Returns: None
    self.models = model_list
    self.X_train, self.y_train = DataProcess(dataset_train).get_data()
    self.X_test, self.y_test = DataProcess(dataset_test).get_data()
    self.epochs = epochs
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def get_accuracies(self) -> list:     # get the accuracy list
    return [np.mean(m.predict(self.X_test) == self.y_test) for m in self.models]
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def plot_losses(self):                # plot the loss curves of models
    for m in self.models:
      plt.plot(m.loss, label=m.name)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Curves')
    plt.legend()
    plt.show()
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _plot_single_decision(            # plot the decision of one model
    self                               ,# Args: 
    model                              ,# - model to plot
    ax                                 ,# - subplot axis
    get_training: bool=True            ,# - plot training or test data 
    resolution  : float=0.1            ,# - figure resolution
  )                                    :# Returns: None
    # which set to plot
    X = self.X_train if get_training else self.X_test
    y = self.y_train if get_training else self.y_test

    # set ranges
    f1_min, f1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    f2_min, f2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    f1, f2 = np.meshgrid(np.arange(f1_min, f1_max, resolution), \
                         np.arange(f2_min, f2_max, resolution))

    # predict
    ypred_onehot = model.predict(np.c_[f1.ravel(), f2.ravel()])
    ypred_int = np.argmax(ypred_onehot, axis=1).reshape(f1.shape)

    # plot
    y_int = np.argmax(y, axis=1)
    ax.contourf(f1, f2, ypred_int, cmap=plt.cm.coolwarm, alpha=0.8)
    ax.scatter(X[:, 0], X[:, 1], c=y_int, cmap=plt.cm.RdYlBu, edgecolors='k', marker='o')
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def plot_decisions(                   # plot decisions of all models
    self                               ,# Args: 
    get_training: bool=True            ,# - plot training or test data 
    resolution  : float=0.1            ,# - figure resolution
  )                                    :# Returns: None
    fig, axes = plt.subplots(1, len(self.models), figsize=(15, 5))
    if len(self.models) == 1:
      axes = [axes]
    for ax, model in zip(axes, self.models):
      self._plot_single_decision(
        model=model, 
        ax=ax, 
        get_training=get_training, 
        resolution=resolution
      )
      title_mode = 'Training' if get_training else 'Testing'
      ax.set_title(f'{title_mode} Decision Region of {model.name}')
    plt.tight_layout()
    plt.show()
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _repeat_once(                     # one slice of repeated training
    self                               ,# Args: 
    round_idx: int                     ,# - round index
    seed     : int                     ,# - random seed
  )                                    :# Returns: accuracy list
    np.random.seed(seed+round_idx)
    for model in self.models:
      model.param_initialization()
      model.train(self.X_train, self.y_train, self.epochs)
    return self.get_accuracies()
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def repeat(                           # repeatedly training
    self                               ,# Args: 
    rounds : int=10                    ,# - total rounds
    seed   : int=42                    ,# - initial seed 
    getplot: bool=False                ,# - whether to get plot
  )                                    :# Returns: statistics
    accuracies = []

    # retrain models
    for r in range(rounds):
      accuracies.append(self._repeat_once(r, seed))

    # analyze matrix
    accuracies = np.array(accuracies)
    stats = {
        'mean': np.mean(accuracies, axis=0),
        'std': np.std(accuracies, axis=0),
        'min': np.min(accuracies, axis=0),
        'max': np.max(accuracies, axis=0)
    }

    # whether to plot
    if getplot:
      plt.boxplot(accuracies, labels=[model.name for model in self.models])
      plt.ylabel('Accuracy')
      plt.title('Accuracy Across Repeats')
      plt.show()

    return stats
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
''' ************************************************************************ '''
''' Define Class CartesianAnalyzer ***************************************** '''
''' ************************************************************************ '''
# --------------------------------------#------------------------------------- #
class CartesianAnalyzer(Analyzer):      # analyze a model with various settings
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args:  
    basic_model                        ,# - the basic model
    eta_scheduler_list                 ,# - list of learning rate scheduler
    optimizer_list                     ,# - list of optimizers
    dataset_train                      ,# - training set
    dataset_test                       ,# - test set
    epochs=100                         ,# - training epochs
  ):
    model_list = [
      FNN(eta_scheduler=eta_scheduler, optimizer=optimizer) \
        for eta_scheduler in eta_scheduler_list \
        for optimizer in optimizer_list
    ]
    super().__init__(model_list, dataset_train, dataset_test, epochs)
    self.sync_layers(basic_model)
    self.sync_params()
  # -------------------------------------------------------------------------- #
  # -------------------------------------------------------------------------- #
  def sync_layers(self, basic_model):
    for layer in basic_model.layer_list:
      for model in self.models:
        _neurons = layer.neurons
        _activation = layer.activation
        _dropout_rate = layer.dropout.rate if layer.dropout is not None else 0
        _use_bn = True if layer.batch_normalization is not None else False
        model.add_layer(_neurons, _activation, _dropout_rate, _use_bn)
  # -------------------------------------------------------------------------- #
  # -------------------------------------------------------------------------- #
  def sync_params(self):
    base_params = self.models[0].optimizer.get_params_clone()
    for model in self.models:
      model.optimizer.set_params_clone(base_params)
  # -------------------------------------------------------------------------- #
  # -------------------------------------------------------------------------- #
  def _repeat_once(self, round_idx, seed=None):
    np.random.seed(seed+round_idx)
    self.models[0].param_initialization()
    self.sync_params()
    for model in self.models:
      model.train(self.X_train, self.y_train, self.epochs)
    return self.get_accuracies()
  # -------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------- #