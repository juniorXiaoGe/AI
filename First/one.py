import numpy as np
import sklearn.preprocessing as sp

samples=np.array([
    [3.0, -1.0, 2.0],
    [0.0, 4.0, 3.0],
    [1.0, -4.0, 2.0]
])
# print(samples)
print(samples.mean(axis=0))
print(samples.std(axis=0))

examples=samples.copy()
for col in examples.T:
    col_mean=col.mean()
    col_std=col.std()
    col-=col_mean
    col/=col_std


print(examples)
print("~~~~~~~~~~~~~~~~~~~~~~~~~~~")
print(examples.mean(axis=0))
print(examples.std(axis=0))
print("~~~~~~~~~~~~~~~~~~~~~~~~~~~")
std_samples = sp.scale(samples) # 求标准移除
print(examples)
print(examples.mean(axis=0))
print(examples.std(axis=0))