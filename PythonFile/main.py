import NeuralNetwork as nn
import numpy as np

# --------------------------------------#------------------------------------- #
def run_PCA(                            # run PCA
  augmentations: list=None              # augmentation list
):
  augmentations = augmentations or [nn.identity]
  folder_RGB_PCA = nn.Folder_RGB_PCA(
    component_cnt=2, 
    pre_std=True, 
    post_std=True, 
    augmentations=augmentations
  )
  folder_RGB_PCA.fit(
    input_folder="Data/Data_train", 
    output_name="train"  
  )
  folder_RGB_PCA.transform(
    input_folder="Data/Data_test", 
    output_name="test"
  )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def proposed_layer_2_model():
  # set learning rate scheduler
  sch = nn.EtaScheduler(min_epoch=10)
  sch.add_piece(func=nn.make_lin_warmup(), duration_hint=100, base_eta=0.02)
  sch.add_piece(func=nn.make_constant(), duration_hint=600, base_eta=0.02)
  sch.add_piece(func=nn.make_exp_decay(gamma=0.9), duration_hint=300, base_eta=0.02)

  # set optimizer
  opt = nn.SGD()

  # set model
  model = nn.FNN(
    eta_scheduler=sch,
    optimizer=opt, 
    input_std=False, 
    name="Proposed-2-layer-SGD"
  )

  # set layers
  model.add_layer(neurons=2)
  model.add_layer(neurons=16, activation=nn.ReLU, dropout_rate=0.2, use_bn=True)
  model.add_layer(neurons=3, activation=nn.softmax)

  return model
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def proposed_layer_3_model():
  # set learning scheduler
  sch = nn.EtaScheduler(min_epoch=10)
  sch.add_piece(func=nn.make_lin_warmup(), duration_hint=200, base_eta=0.015)
  sch.add_piece(func=nn.make_constant(), duration_hint=400, base_eta=0.015)
  sch.add_piece(func=nn.make_exp_decay(gamma=0.9), duration_hint=400, base_eta=0.015)

  # set optimizer
  opt = nn.SGD(l2_lambda=1e-3, init_scalar=0.005)

  # set model
  model = nn.FNN(
    eta_scheduler=sch,
    optimizer=opt,
    input_std=False, 
    name="Proposed 3-layer-SGD"
  )

  # set activation function
  ReLU_6 = nn.make_relu(leaky_slope=0.0, upper_bound=6)

  # set layers
  model.add_layer(neurons=2)
  model.add_layer(neurons=16, activation=ReLU_6, dropout_rate=0.2, use_bn=True)
  model.add_layer(neurons=8, activation=ReLU_6, dropout_rate=0.2, use_bn=True)
  model.add_layer(neurons=3, activation=nn.softmax)

  return model
# --------------------------------------#------------------------------------- #

# run PCA
run_PCA(augmentations=[nn.identity, nn.noise, nn.blur])

model_2_layer = proposed_layer_2_model()
model_3_layer = proposed_layer_3_model()

# analyzer for comparison of the proposed models
analyzer = nn.Analyzer(
  [model_2_layer, model_3_layer],
  "PCA_result_Data/train.csv", 
  "PCA_result_Data/test.csv"
)

# analyzer for various optimizers
"""
analyzer = nn.CartesianAnalyzer(
  basic_model=model_3_layer,
  eta_scheduler_list=[model_3_layer.eta_scheduler],
  optimizer_list=[nn.Adam(), nn.SGD(), nn.Momentum()],
  dataset_train="PCA_result_Data/train.csv",
  dataset_test="PCA_result_Data/test.csv"
)
"""

# accracy analysis
print(analyzer.repeat(rounds=20, seed=42, getplot=True))

# plot loss curves
analyzer.plot_losses()

# plot decision regions
# analyzer.plot_decisions(get_training=True)
analyzer.plot_decisions(get_training=False)
