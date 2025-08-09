import numpy as np
import sklearn.linear_model as lm
import sklearn.metrics as sm
import matplotlib.pyplot as mp
import sklearn.pipeline as pl
import sklearn.preprocessing as sp

from second.one import model

train_x,train_y=[],[]

with open("poly_sample.txt" ,"rt") as f:
    for line in f.readlines():
        data=[float(substr) for substr in line.split(",")]
        train_x.append(data[:-1])
        train_y.append(data[-1])

train_x=np.array(train_x)
train_y=np.array(train_y)

model=pl.make_pipeline(sp.PolynomialFeatures(3),
lm.LinearRegression())

model.fit(train_x,train_y)

pred_train_y=model.predict(train_x)

err4=sm.r2_score(train_y,pred_train_y)
print(err4)


test_x=np.linspace(train_x.min(),train_x.max(),1000)
pre_test_y=model.predict(test_x.reshape(-1,1))

mp.figure('Polynomial Regression', facecolor='lightgray')
mp.title("mygood",fontsize=20)
mp.xlabel('x', fontsize=14)
mp.ylabel('y', fontsize=14)
mp.tick_params(labelsize=10)
mp.grid(linestyle=':')
mp.scatter(train_x, train_y, c='dodgerblue', alpha=0.8, s=60, label='Sample')
mp.plot(test_x, pre_test_y, c='orangered', label='Regression')

mp.legend()
mp.show()