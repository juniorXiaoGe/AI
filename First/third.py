import numpy as np
import matplotlib.pyplot as mp
from mpl_toolkits.mplot3d import Axes3D

# 训练数据
train_x = np.array([0.5, 0.6, 0.8, 1.1, 1.4])
train_y = np.array([5.0, 5.5, 6.0, 6.8, 7.0])

# 梯度下降参数
n_epochs = 1000  # 迭代次数
irate = 0.01  # 学习率
epochs = []  # 记录迭代次数
losses = []  # 记录损失值

# 初始化参数
w0, w1 = [1.0], [1.0]

# 梯度下降迭代过程
for i in range(1, n_epochs + 1):
    epochs.append(i)

    # 计算当前预测值
    current_w0 = w0[-1]
    current_w1 = w1[-1]
    y_pred = current_w0 + current_w1 * train_x

    # 计算损失
    loss = np.sum((train_y - y_pred) ** 2) / 2
    losses.append(loss)

    # 计算梯度
    d0 = -np.sum(train_y - y_pred)
    d1 = -np.sum((train_y - y_pred) * train_x)

    # 更新参数
    new_w0 = current_w0 - irate * d0
    new_w1 = current_w1 - irate * d1

    w0.append(new_w0)
    w1.append(new_w1)

    # 每100轮打印一次训练进度
    if i % 100 == 0:
        print(f"迭代次数: {i}, w0={new_w0:.4f}, w1={new_w1:.4f}, 损失={loss:.4f}")

# 关键修复：确保w0、w1和losses的长度一致
# 我们保留完整的参数历史和对应的损失值
w0_params = np.array(w0[1:])  # 从第1个元素开始，共1000个元素
w1_params = np.array(w1[1:])  # 从第1个元素开始，共1000个元素
loss_values = np.array(losses)  # 正好1000个元素，与参数数组长度匹配

# 1. 绘制损失函数随迭代次数的变化
mp.figure("Loss Curve", facecolor="lightgray")
mp.title("Loss vs Epochs", fontsize=20)
mp.xlabel("Epochs", fontsize=14)
mp.ylabel("Loss", fontsize=14)
mp.grid(linestyle=":")
mp.plot(epochs, losses, c="blue", label="Training Loss")
mp.legend()
mp.tight_layout()

# 2. 绘制训练数据与拟合直线
pred_y = w0_params[-1] + w1_params[-1] * train_x
mp.figure("Linear Regression Result", facecolor="lightgray")
mp.title("Linear Regression", fontsize=20)
mp.xlabel("X", fontsize=14)
mp.ylabel("Y", fontsize=14)
mp.grid(linestyle=":")
mp.scatter(train_x, train_y, c="blue", label="Training Data")
mp.plot(train_x, pred_y, c="red", label="Fitted Line")
mp.legend()
mp.tight_layout()

# 3. 绘制3D损失函数曲面与参数优化路径
# 创建参数网格
w0_range = np.linspace(3, 7, 100)
w1_range = np.linspace(2, 5, 100)
grid_w0, grid_w1 = np.meshgrid(w0_range, w1_range)

# 计算网格上每个点的损失值
flat_w0 = grid_w0.ravel()
flat_w1 = grid_w1.ravel()
flat_loss = []

for w0_val, w1_val in zip(flat_w0, flat_w1):
    y_pred = w0_val + w1_val * train_x
    loss = np.sum((train_y - y_pred) ** 2) / 2
    flat_loss.append(loss)

grid_loss = np.array(flat_loss).reshape(grid_w0.shape)

# 绘制3D图像
mp.figure("Loss Function Surface", facecolor="lightgray")
ax = mp.gca(projection='3d')
ax.set_title("Loss Function & Optimization Path", fontsize=16)
ax.set_xlabel('w0 (Intercept)', fontsize=12)
ax.set_ylabel('w1 (Slope)', fontsize=12)
ax.set_zlabel('Loss', fontsize=12)

# 绘制损失函数曲面
surf = ax.plot_surface(grid_w0, grid_w1, grid_loss,
                       rstride=5, cstride=5, cmap='jet', alpha=0.7)
mp.colorbar(surf, shrink=0.5, aspect=5)

# 现在三个数组长度一致，可以正常绘制
ax.plot(w0_params, w1_params, loss_values, 'o-', c='red', markersize=5,
        linewidth=1, label='Optimization Path')
ax.legend(loc='upper right')

mp.tight_layout()
mp.show()
