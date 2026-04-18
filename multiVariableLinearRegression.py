import pandas as pd
import matplotlib.pyplot as mt
data=pd.read_csv('./multiData.csv')
data['Hours']=data['Hours']/10
data['Sleep']=data['Sleep']/10
data['PreviousMarks']=data['PreviousMarks']/100
data['FinalMarks']=data['FinalMarks']/100
def gradient(hours,sleep,prev_marks,final_marks,w1,w2,w3,lr,b):
    y_pred=[]
    for i in range(len(hours)):
        # print(hours[i],sleep[i],prev_marks[i])
        yi=w1*hours[i]+w2*sleep[i]+w3*prev_marks[i]+b
        y_pred.append(yi)
    dw1=0
    dw2=0
    dw3=0
    db=0
    for j in range(len(hours)):
        # print(final_marks[j])
        diff=final_marks[j]-y_pred[j]
        dw1+=diff*hours[j]
        dw2+=diff*sleep[j]
        dw3+=diff*prev_marks[j]
        db+=diff
    n=len(hours)
    dw1*=(-2/n)
    dw2*=(-2/n)
    dw3*=(-2/n)
    db*=(-2/n)
    w1=w1-lr*dw1
    w2=w2-lr*dw2
    w3=w3-lr*dw3
    b=b-lr*db
    return w1,w2,w3,b
w1=0
w2=0
w3=0
b=0
lr=0.001
for epoch in range(1000):
    w1,w2,w3,b=gradient(data.Hours.values,data.Sleep.values,data.PreviousMarks.values,data.FinalMarks.values,w1,w2,w3,lr,b)
    # if epoch%50==0:
    #     print(f"epoch:{epoch}")
    #     print(f"w1:{w1}\nw2:{w2}\nw3:{w3}\nb:{b}")
print(w1,w2,w3,b)
test_hours=3/10
test_sleep=6/10
test_prev_marks=50/100
test_final=w1*test_hours+w2*test_sleep+w3*test_prev_marks+b
print(f"final marks:{test_final*100}")
