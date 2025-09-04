''' ************************************************************************ '''
''' Load models ************************************************************ '''
''' ************************************************************************ '''
# ---------------------------------------------------------------------------- #
'''
# Parts of FNN is highly decoupled in my code.
# It is recommended to describe your own model as below.
def my_model():
  # Pack your model settings together in a function
  # It is easier to maintain and test
  # -------------------------------------------------------------------------- #
  # Set your own learning rate scheduler
  # If you skip this part, default scheduler (eta=0.01) will be used
  sch = EtaScheduler(min_epoch=10)

  # 1.You may add piece with scheduler functions provided
  #   make_constant()
  #   make_linear_warmup()
  #   make_cosine_decay()
  #   make_exp_decay()
  #   make_power_decay()
  # Example:
  sch.add_piece(func=make_linear_warmup(), duration_hint=100, base_eta=0.02)

  # 2.You may define your own functions by:
  sch.add_piece(func=myFunc, duration_hint=my_hint, base_eta=my_eta)

  # 3.duration_hint will be normalized
  #   You may set the hints in any scale you like
  #   Note the epoch ranges might be distorted if hints varies too widely
  # -------------------------------------------------------------------------- #
  # Set your own optimizer
  # If you skip this part, default optimizer (SGD()) will be used
  opt = Adam( l1_lambda=0.0,  \
              l2_lambda=1e-4, \
              beta1=0.95,     \
              beta2=0.95,     \
              epsilon=1e-9    )
  # 1.You can use optimizer functions provided:
  #   Adam()
  #   SGD()
  #   Momentum()
  #   Please refer to 'Optimizer' cell for more details

  # 2.You can define your own functions by:
  #   class myOpt(Optimizer):
  #     def _init_state(self)
  #     def step(self, eta=learning_rate)
  # -------------------------------------------------------------------------- #
  # Set your own activation function(s)
  # 1.You can use activation functions provided:
  #   ReLU
  #   swish
  #   leakyReLU
  #   sigmoid
  #   softmax#
  #   ELU

  # 2.You can use function factories provided:
  myAct = make_relu(leaky_slope=0.02, upper_bound=6)
  #   return z > 0? min(z, 6): 0.02z

  # 3.You can define your own function as below:
  myAct = ActivationFunction(np.tanh, 1-np.tanh(z)**2, "tanh")
  # -------------------------------------------------------------------------- #
  # Set your own model
  model = FNN(eta_scheduler=sch ,
              optimizer=opt     ,
              input_std=False   ,
              name = myFNN
              )

  # Set layers
  model.add_layer(neurons=2)
  model.add_layer(neurons=16, activation=ReLU, dropout_rate=0.2, use_bn=True)
  model.add_layer(neurons=3, activation=softmax)

  return model
'''