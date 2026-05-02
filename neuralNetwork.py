import numpy as np
from tensorflow.keras.datasets import mnist
class neurals():
    def softmax(self,Z):
        Z_stable=Z-np.max(Z,axis=1,keepdims=True)
        Z_exp=np.exp(Z_stable)
        return Z_exp/np.sum(Z_exp,axis=1,keepdims=True)
    def forward_pass(self,X,W1,b1,W2,b2,W3,b3):
        Z1=X@W1.T+b1
        A1=np.maximum(0,Z1)
        Z2=A1@W2.T+b2
        A2=np.maximum(0,Z2)
        Z3=A2@W3.T+b3
        return Z1,A1,Z2,A2,Z3
    def backward_pass(self,Z3,Z2,Y,A1,A2,Z1,X,W1,b1,W2,b2,W3,b3,lr):
        n=X.shape[0]
        y_pred=self.softmax(Z3)
        dz3=y_pred-Y  
        dA2=dz3@W3
        dz2=dA2*(Z2>0)
        dw3=(dz3.T@A2)/n
        db3=np.sum(dz3,axis=0,keepdims=True)/n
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
        W3-=lr*dw3
        b3-=lr*db3
        return W1,W2,W3,b1,b2,b3
(X_train,Y_train),(X_test,Y_test)=mnist.load_data()
X_train=X_train.reshape(-1,28*28)/255   #flatten the matrix  #data normalization i.e,converting values to range 0-1
Y_train=np.eye(10)[Y_train]   #one hot encoded output
#print(X_train.shape)
samples=X_train.shape[0]
features=len(X_train[0])
neurons1=128
neurons2=64
classes=10
W1=np.random.randn(neurons1,features)*np.sqrt(2/features)
b1=np.zeros((1,neurons1))
W2=np.random.randn(neurons2,neurons1)*np.sqrt(2/neurons1)
b2=np.zeros((1,neurons2))
W3=np.random.randn(classes,neurons2)*np.sqrt(2/neurons2)
b3=np.zeros((1,classes))
lr=0.01
epochs=50
instance=neurals()
batch=100
# for epoch in range(epochs):
#     for i in range(0,samples,batch):
#         X_batch=X_train[i:i+batch]
#         Y_batch=Y_train[i:i+batch]
#         Z1,A1,Z2,A2,Z3=instance.forward_pass(X_batch,W1,b1,W2,b2,W3,b3)
#         W1,W2,W3,b1,b2,b3=instance.backward_pass(Z3,Z2,Y_batch,A1,A2,Z1,X_batch,W1,b1,W2,b2,W3,b3,lr)
#         y_pred=instance.softmax(Z3)
#     if epoch%5==0:
#         loss=-np.mean(np.sum(Y_batch*np.log(y_pred+1e-9),axis=1))
#         print(f"epoch:{epoch} loss:{loss}")
#print(W1,W2,W3,b1,b2,b3)
# np.save("W1.npy",W1)
# np.save("W2.npy",W2)
# np.save("W3.npy",W3)
# np.save("b1.npy",b1)
# np.save("b2.npy",b2)
# np.save("b3.npy",b3)
W1=np.load("W1.npy")
W2=np.load("W2.npy")
W3=np.load("W3.npy")
b1=np.load("b1.npy")
b2=np.load("b2.npy")
b3=np.load("b3.npy")
X_test=X_test.reshape(-1,28*28)/255
test_Z1=X_test@W1.T+b1
test_A1=np.maximum(0,test_Z1)
test_Z2=test_A1@W2.T+b2
test_A2=np.maximum(0,test_Z2)
test_Z3=test_A2@W3.T+b3
prediction=np.argmax(instance.softmax(test_Z3),axis=1)
accuracy=np.mean(prediction==Y_test)
print(f"Accuracy:{accuracy*100}")
import cv2
image=cv2.imread("./test_0.png",0)
_,image=cv2.threshold(image,100,255,cv2.THRESH_BINARY)
image=255-image
coord=np.column_stack(np.where(image>0))
ymin,xmin=coord.min(axis=0)
ymax,xmax=coord.max(axis=0)
digit=image[ymin:ymax+1,xmin:xmax+1]
digit=cv2.resize(digit,(20,20))
canvas=np.zeros((28,28))
canvas[4:24,4:24]=digit
canvas=canvas/255
canvas=canvas.reshape(1,-1)
image_z1=canvas@W1.T+b1
image_A1=np.maximum(0,image_z1)
image_z2=image_A1@W2.T+b2
image_A2=np.maximum(image_z2,0)
image_z3=image_A2@W3.T+b3
print(f"predicted output is:{np.argmax(instance.softmax(image_z3),axis=1)}")
