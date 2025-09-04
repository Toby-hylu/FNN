#Feedforward Neural Network

This project describes a fully customized **feedforward neural network** (FNN) with Python. You may define the followings all by yourself: 

* Layer settings including neurons, activation function, drop out and whether to use batch normalization of each layer
* Optimizer: with SGD, Momentum and Adam provided.
* Learning Rate Scheduler: arrange your own eta by epochs

This project was written for RGB image classification, originally. Thus, the PCA part only provides the method: do PCA to R, G and B channels respectively and combine them together as a vector, than do PCA again to the vector. If you need any other PCA method, please realize it on the basis of provided codes. 

Also, the `Analyzer` class can analyze a list of models, including: 

* Training on the dataset
* Try various seeds of initialization
* Analyze max, min, std and mean accuracies of the models
* Plot box plot of the accuracies
* Plot loss curves
* Plot decision regions

Please define the models as the proposed. Despite, the proposed models are only proved performing well on a small dataset. They are no more than examples for this package. 

This package depends on merely numpy, matplotlib, opencv and pandas. The opencv package is for PCA. If your goal is not to analyze figures, you might modify the pca part. 