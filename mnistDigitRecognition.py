import numpy as np
from tensorflow.keras.datasets import mnist
(X_train,Y_train),(X_test,Y_test)=mnist.load_data()
print(len(X_train),len(Y_train))