import numpy as np

z_true = np.array([20,13,73])
x = np.array([1,2]) #вход 1 слоя
# веса и биас подобраны вручную для теста сходимости:
w = np.array([
    [0, 0.01, 0.02],
    [0.02, 0.03, 0.01],
])
w2 = np.array([
    [0.02, 0.01, 0.02],
    [-0.04, -0.05, 0.02],
    [0.09, -0.02, 0.02],
])          
bias = np.array([0.1, 0.003, -0.51])
bias2 = np.array([0.03 ,0.06 ,0.07])

z = 0
z2 = 0

def relu(z):
    z = np.maximum(0,z)
    return z
def relu_derivative(z):
    return z>0

learning_rate = 0.001 #шаг обучения
out1 = relu(z) #вход 2 слоя

velocity_w = np.zeros([2,3])
velocity_w2 = np.zeros([3,3])
velocity_bias = np.zeros([1,3])
velocity_bias2 = np.zeros([1,3])

momentum = 0.6
score = 0
max_iters = 500
while (np.abs(z2 - z_true) > 0.01).any() and max_iters != 0:
    max_iters -= 1

    z = x @ w + bias
    out1 = relu(z) # вывод 1 слоя
    z2 = out1 @ w2 + bias2 # вывод 2 слоя
    d_loss = -2 * (z_true - z2) # loss

    dz2 = d_loss @ w2.T
    dz = dz2 * relu_derivative(out1)
    dw = x.reshape(2,1) @ dz.reshape(1,3)
    dw2 = out1.reshape(3,1) @ dz2.reshape(1,3)

    velocity_w = velocity_w * momentum - learning_rate * dw
    velocity_w2 = velocity_w2 * momentum - learning_rate * dw2
    velocity_bias = velocity_bias * momentum - learning_rate * dz
    velocity_bias2 = velocity_bias2 * momentum - learning_rate* dz2

    """обновление весов и биас с учетом направления векторов:"""
    w = w + velocity_w
    w2 = w2 + velocity_w2
    bias = bias + velocity_bias
    bias2 = bias2 + velocity_bias2
    print(z2)
    score += 1 #счет итераций
print(score) #222