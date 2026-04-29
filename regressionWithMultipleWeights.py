import numpy as np
import pandas as pd
def softmax(Z):
    Z_stable = Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(Z_stable)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
def gradient(X,W,b,y,lr):
    n=X.shape[0]
    W_T=W.T
    z=X@W_T+b
    y_pred=softmax(z)
    error=y_pred-y
    dw=(error.T@X)/n
    db=np.sum(error,axis=0,keepdims=True)/n
    W-=lr*dw
    b-=lr*db
    return W,b
data=pd.read_csv('multiData.csv')
data['Hours']=data['Hours']/10
data['Sleep']=data['Sleep']/10
data['PreviousMarks']=data['PreviousMarks']/100
X=data[['Hours','Sleep','PreviousMarks']].values 
Y=data[['class0','class1','class2','class3']].values
W=np.zeros((4,3))
b=np.zeros((1,4))
lr=0.01
for epoch in range(3000):
    W,b=gradient(X,W,b,Y,lr)
#print(W,b)
test=pd.read_csv('test.csv')
test_X=test[['Hours','Sleep','PreviousMarks']].values
test_X[:,0]/=10
test_X[:,1]/=10
test_X[:,2]/=100
result=test_X@W.T+b
final=softmax(result)
print(final)
pred=np.argmax(final,axis=1)
print(pred)
actual=np.argmax(test[['class0','class1','class2','class3']].values,axis=1)
accuracy=np.mean(pred==actual)
print(accuracy*100)