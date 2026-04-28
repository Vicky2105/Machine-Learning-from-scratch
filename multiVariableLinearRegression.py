import pandas as pd
import numpy as np
import matplotlib.pyplot as mt
data=pd.read_csv('./multiData.csv')
data['Hours']=data['Hours']/10
data['Sleep']=data['Sleep']/10
data['PreviousMarks']=data['PreviousMarks']/100
data['FinalMarks']=data['FinalMarks']/100
def gradient(X,Y,W,lr,b):
    n=X.shape[0]
    y_pred=X@W+b    
    error=y_pred-Y
    dw=(2/n)*(X.T@error)
    db=(2/n)*np.sum(error)
    W-=lr*dw
    b-=lr*db
    return W,b
w1=0
w2=0
w3=0
b=0
lr=0.001
X=data[['Hours','Sleep','PreviousMarks']].values
Y=data['FinalMarks'].values.reshape(-1,1)
W=np.zeros((3,1))
b=0
for epoch in range(1000):
    W,b=gradient(X,Y,W,lr,b)
    # if epoch%50==0:
    #     print(f"epoch:{epoch}")
    #     print(f"w:{W}\nb:{b}")
test_hours=3/10
test_sleep=6/10
test_prev_marks=50/100
test_X=np.array([[test_hours,test_sleep,test_prev_marks]])
test_final=test_X@W+b
print(f"final marks:{test_final*100}")
