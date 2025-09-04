# --------------------------------------#-------------------#----------------- #
# Augmentor                             # Accept args:      = default
from .augmentor import Augmentor        #
from .augmentor import make_identity    #   None
from .augmentor import make_rotate      #   discrete        = 4
from .augmentor import make_flip        #   None
from .augmentor import make_add_noise   #   std             = 0.1
from .augmentor import make_blur        #   kernel_size     = 5
from .augmentor import make_bright      #   delta           = 0.1
from .augmentor import make_contrast    #   delta           = 0.1
from .augmentor import make_crop        #   crop_rate       = 0.1
from .augmentor import make_color_shift #   delta           = 0.1
# --------------------------------------#------------------------------------- #
# Pre-defined activation functions
from .augmentor import identity
from .augmentor import rotate
from .augmentor import flip
from .augmentor import noise
from .augmentor import blur
# --------------------------------------#------------------------------------- #
# Standardizer
from .standardizer import Standardizer  #   epsilon         = 1e-8
# --------------------------------------#------------------------------------- #
# PCA
from .pca import Folder_RGB_PCA         #   component_cnt   = 2
#                                       #   pre_std         = False
#                                       #   post_std        = False
#                                       #   augmentations   = None
# --------------------------------------#------------------------------------- #
# Activation
from .activation import ActivationFunction
from .activation import make_relu       #   leaky_slope     = 0.0
#                                       #   upper_bound     = None
from .activation import make_swish      #   beta            = 1.0
from .activation import make_elu        #   alpha           = 1.0
# --------------------------------------#------------------------------------- #
# Pre-defined activation functions
from .activation import ReLU            #
from .activation import leakyReLU       #
from .activation import swish           #
from .activation import ELU             #
from .activation import sigmoid         #
from .activation import softmax         #  w/o deriv
# --------------------------------------#------------------------------------- #
# Dropout
from .dropout import Dropout            #   rate            = 0.2
# --------------------------------------#------------------------------------- #
# Batch Normalization
from .batchnorm import BatchNorm        #   momentum        = 0.9
#                                       #   epsilon         = 1e-5
#                                       #   learning_rate   = 0.01
# --------------------------------------#------------------------------------- #
# Layer
from .layer import Layer                #
# --------------------------------------#------------------------------------- #
# Learning Rate Scheduler
from .lrscheduler import make_constant  #   constant        = 1.0
from .lrscheduler import make_lin_warmup
from .lrscheduler import make_cos_decay
from .lrscheduler import make_exp_decay #   gamma           = 0.1
from .lrscheduler import make_pwr_decay #   gamma           = 2.0
from .lrscheduler import EtaScheduler
# --------------------------------------#------------------------------------- #
# Optimizer                             #           shared parameters
from .optimizer import Optimizer
#                                       #   l1_lambda       = 0.0
#                                       #   l2_lambda       = 0.0
#                                       #   init_scaler     = 0.01
from .optimizer import SGD              #
from .optimizer import Adam             #   beta1           = 0.9
#                                       #   beta2           = 0.999
#                                       #   epsilon         = 1e-8
from .optimizer import Momentum         #   gamma           = 0.9
# --------------------------------------#------------------------------------- #
# Data Process
from .dataprocess import DataProcess
# --------------------------------------#------------------------------------- #
# FNN
from .fnn import FNN
# --------------------------------------#------------------------------------- #
# Analyzer
from .analyzer import Analyzer
from .analyzer import CartesianAnalyzer
# --------------------------------------#------------------------------------- #