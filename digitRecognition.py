import pandas as pd
import numpy as np
import matplotlib.pyplot as mt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split 
def softmax(Z):
    z_stable=Z-np.max(Z,axis=1,keepdims=True)
    z_exp=np.exp(z_stable)
    return z_exp/np.sum(z_exp,axis=1,keepdims=True)
def gradient(X,Y,W,b,lr,samples):
    z=X@W.T+b
    y_pred=softmax(z)
    error=y_pred-Y
    # loss=-np.mean(np.sum(Y*np.log(y_pred+1e-9), axis=1))
    # print(f"loss:{loss}")
    dw=(error.T@X)/samples
    db=(np.sum(error,axis=0,keepdims=True))/samples
    W-=lr*dw
    b-=lr*db
    return W,b
digits=load_digits()
X=digits.data
Y=digits.target
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
X_test/=16
X_train/=16
Y_train=np.eye(10)[Y_train]
#print(Y_train[0][0])
# mt.imshow(digits.images[0],cmap=mt.cm.gray_r)
# mt.show()
samples=len(X_train)
features=len(X_train[0])
#print(samples,features)
W=np.zeros((10,features))
b=np.zeros((1,10))
lr=0.1

for epoch in range(3000):
    W,b=gradient(X_train,Y_train,W,b,lr,samples)
    if epoch % 500 == 0:
        z=X_train @ W.T + b
        y_pred=softmax(z)
        loss=-np.mean(np.sum(Y_train*np.log(y_pred+1e-9),axis=1))
        print("Epoch:", epoch, "Loss:", loss)
z_test=X_test@W.T+b
test_pred=softmax(z_test)
prediction=np.argmax(test_pred,axis=1)
accuracy=np.mean(prediction==Y_test)
print(f"Accuracy:{accuracy*100}")