import pandas as pd
import matplotlib.pyplot as mt
def loss_function(Hours,Marks,m,b,lr):
    y_pred=[]
    for xi in Hours:
        yi=m*xi+b
        y_pred.append(yi)
    dm=0
    db=0
    for i in range(len(Hours)):
        diff=Marks[i]-y_pred[i]
        dm+=Hours[i]*(diff) 
        db+=diff
    dm=(dm*-2)/len(Hours)
    db=(db*-2)/len(Hours)
    m=m-lr*dm
    b=b-lr*db
    return m,b

data=pd.read_csv("./data.csv")
mt.scatter(data.Hours,data.Marks)
m=0
b=0
lr=0.01
for epoch in range(1000):
    m,b=loss_function(data.Hours,data.Marks,m,b,0.01)

    if epoch%20==0:
        mt.clf()
        mt.scatter(data.Hours,data.Marks)
        y_line=m*data.Hours+b
        mt.plot(data.Hours,y_line,color="Green")
        mt.pause(0.3)
print(m,b)
train=8
final_line=m*data.Hours+b
mt.plot(data.Hours,final_line,color="red")
print(m*train+b)
mt.show()
