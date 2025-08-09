import numpy as np
import sklearn.linear_model as lm
import sklearn.metrics as sm
import matplotlib.pyplot as mp


train_x = np.array([[0.5], [0.6], [0.8], [1.1], [1.4]]) # 输入集
train_y = np.array([5.0, 5.5, 6.0, 6.8, 7.0])

model=lm.LinearRegression()
model.fit(train_x,train_y)
pred_y=model.predict(train_x)

print("coef:",model.coef_)
print("intercept",model.intercept_)

mp.figure("'Linear Regression',",facecolor="lightgray")
mp.title("Linear Regression",fontsize=20)
mp.xlabel("X",fontsize=14)
mp.ylabel("y",fontsize=14)
mp.tick_params(labelsize=10)
mp.grid(linestyle=":")

mp.scatter(train_x,train_y,c="blue",alpha=0.8,s=60,label="sample")

mp.plot(train_x,pred_y,c="orangered",label="regression")
mp.legend()
mp.show()