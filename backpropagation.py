import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from tensorflow.keras.datasets import mnist
class backpropagation():
    def softmax(self,Z):
        Z_stable=Z-np.max(Z,axis=1,keepdims=True)
        Z_exp=np.exp(Z_stable)
        return Z_exp/np.sum(Z_exp,axis=1,keepdims=True)
    def forward_pass(self,X,W1,b1,W2,b2):
        Z1=X@W1.T+b1
        A1=np.maximum(0,Z1)
        Z2=A1@W2.T+b2
        return Z1,A1,Z2
    def backward_pass(self,Z2,Y,A1,Z1,X,W1,b1,W2,b2,lr):
        n=X.shape[0]
        #print(n)
        y_pred=self.softmax(Z2)
        dz2=y_pred-Y  
        dw2=(dz2.T@A1)/n
        db2=np.sum(dz2,axis=0,keepdims=True)/n
        dA1=dz2@W2
        dz1=dA1*(Z1>0)
        dw1=(dz1.T@X)/n
        db1=np.sum(dz1,axis=0,keepdims=True)/n
        W1-=lr*dw1
        b1-=lr*db1
        W2-=lr*dw2
        b2-=lr*db2
        return W1,W2,b1,b2
# digits=load_digits()
# X=digits.data
# X=X/16
# Y=digits.target
# X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
# Y_train=np.eye(10)[Y_train]
(X_train,Y_train),(X_test,Y_test)=mnist.load_data()
X_train=X_train.reshape(-1,28*28)/255   #flatten the matrix  #data normalization i.e,converting values to range 0-1
Y_train=np.eye(10)[Y_train]   #one hot encoded output
#print(X_train.shape)
samples=X_train.shape[0]
features=len(X_train[0])
#print(samples,features)
neurons=128
classes=10
W1=np.random.randn(neurons,features)*np.sqrt(2/features)
b1=np.zeros((1,neurons))
W2=np.random.randn(classes,neurons)*np.sqrt(2/neurons)
b2=np.zeros((1,classes))
lr=0.01
instance=backpropagation()
epoches=50
batch=100
# for epoch in range(epoches):
#     for i in range(0,samples,batch):
#         X_batch=X_train[i:i+batch]
#         Y_batch=Y_train[i:i+batch]
#         Z1,A1,Z2=instance.forward_pass(X_batch,W1,b1,W2,b2)
#         W1,W2,b1,b2=instance.backward_pass(Z2,Y_batch,A1,Z1,X_batch,W1,b1,W2,b2,lr)
#         y_pred = instance.softmax(Z2)
#     if epoch % 5 == 0:
#         loss = -np.mean(np.sum(Y_batch * np.log(y_pred + 1e-9), axis=1))
#         print("Epoch:", epoch, "Loss:", loss)
#print(W1,b1,W2,b2)
# np.save("W1.npy",W1)
# np.save("W2.npy",W2)
# np.save("b1.npy",b1)
# np.save("b2.npy",b2)
W1=np.load("W1.npy")
W2=np.load("W2.npy")
b1=np.load("b1.npy")
b2=np.load("b2.npy")
X_test=X_test.reshape(-1,28*28)/255
test_Z1=X_test@W1.T+b1
test_A1=np.maximum(0,test_Z1)
test_Z2=test_A1@W2.T+b2
prediction=np.argmax(instance.softmax(test_Z2),axis=1)
accuracy=np.mean(prediction==Y_test)
print(f"Accuracy:{accuracy*100}")