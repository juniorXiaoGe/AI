import numpy as np
import pandas as pd
import sklearn.preprocessing as sp


df=pd.read_json("ratings.json")
print(df)

mms=sp.MinMaxScaler(feature_range=(0,1))

df=mms.fit_transform(df)

print(df[:,0])


