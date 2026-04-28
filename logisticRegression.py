import numpy as np
import pandas as pd
import math
def sigmoid(x):
    return 1/(1+np.exp(-x))
def gradient(hours,sleep,result,w1,w2,b,lr):
    y_pred1=hours*w1+sleep*w2+b
    y_pred=sigmoid(y_pred1)
    
    n=len(hours)
    diff=y_pred-result
    dw1=np.sum(hours*diff)/n
    dw2=np.sum(sleep*diff)/n
    db=np.sum(diff)/n
    w1-=dw1*lr
    w2-=dw2*lr
    b-=db*lr
    return w1,w2,b
    
data=pd.read_csv("./logisticData.csv")
hours=data['Hours']
sleep=data['Sleep']
result=data['Result']
w1=w2=b=0
lr=0.001
for epoch in range(1000):
    w1,w2,b=gradient(hours,sleep,result,w1,w2,b,lr)
# print(w1,w2,b)
test=pd.read_csv('./logisticTest.csv')
test_hours=test['Hours']
test_sleep=test['Sleep']
test_exp=test['ExpectedResult']
test=w1*test_hours+w2*test_sleep+b
res=sigmoid(test)
count=0
for i in range(len(res)):
    if res[i]>0.5:
        if test_exp[i]=="pass":
            count+=1
    else :
        if test_exp[i]=="fail":
            count+=1
print(f"Accuracy:{(count/len(res))*100}")
