import numpy as np
from sklearn.datasets import fetch_openml

x,y = fetch_openml('mnist_784', return_X_y=True, as_frame=False)

y_train = np.array(y[:60000], dtype= int) 
y_test = np.array(y[60000:], dtype= int) 
x_train = x[:60000] / 255 # для значений от 0 до 1
x_test = x[60000:] / 255
batch_size = 128 

# веса и биасы
np.random.seed(42)
w1 = np.random.randn(784,128) * np.sqrt(2/784)
w2 = np.random.randn(128,64) * np.sqrt(2/128)
w3 = np.random.randn(64,10)* np.sqrt(2/64)
bias1 = np.zeros(128)
bias2 = np.zeros(64)
bias3 = np.zeros(10)

def relu(rawout):
    rawout = np.maximum(0,rawout)
    return rawout
def relu_derivative(rawout):
    return rawout>0

def softmax(rawout):
    rawout -= rawout.max(axis=1).reshape(rawout.shape[0],1)
    rawout = np.exp(rawout) / np.exp(rawout).sum(axis=1).reshape(rawout.shape[0],1)
    return rawout

def forward(x, w1, bias1, w2, bias2, w3, bias3):
    rawout1 = x @ w1 + bias1
    out1 = relu(rawout1) # вывод 1 слоя
    rawout2 = out1 @ w2 + bias2
    out2 = relu(rawout2) # вывод 2 слоя
    rawout3 = out2 @ w3 + bias3 
    out3 = softmax(rawout3) # вывод 3 слоя
    return out1, out2, out3, rawout1, rawout2, rawout3

def one_hot(label):         # правильные значения к котором должно стремиться обучение
    array = np.zeros([label.shape[0], 10])
    array[np.arange(0,label.shape[0]), label] = 1
    return array

def cross_entropy(out3, label): #loss
    return -np.log(out3[label])

def true_num(out3, y):        # правильность ответов
    predicted = np.argmax(out3, axis=1)
    correct = (predicted == y).sum()
    return (correct / y.shape[0])*100
 
learning_rate = 0.001 #шаг обучения

# значения необходимые для обновления весов и биас:
velocity_w1 = np.zeros([784,128])
velocity_w2 = np.zeros([128,64])
velocity_w3 = np.zeros([64,10])
velocity_bias1 = np.zeros(128)
velocity_bias2 = np.zeros(64)
velocity_bias3 = np.zeros(10)

momentum = 0.95 # #коэффицент памяти для velocity (сколько инерции сохраняется)
correct = 0
max_iters = 50 #кол-во эпох обучения

while max_iters != 0:
    max_iters -= 1
    correct = 0
 

    for batch in range(0,x_train.shape[0],batch_size): # 469 батчей
        x_batch = x_train[batch: batch + batch_size]
        y_batch = y_train[batch: batch + batch_size]
        out1, out2, out3, rawout1, rawout2, rawout3 = forward(x_batch, w1, bias1, w2, bias2, w3, bias3) 

        # дифференциалы для backward:
        d_rawout3 = out3 - one_hot(y_batch) # loss для rawout3
        d_rawout2 = (d_rawout3 @ w3.T) * relu_derivative(out2) 
        d_rawout1 = (d_rawout2 @ w2.T) * relu_derivative(out1) 
        dw1 = (x_batch.T @ d_rawout1) / x_batch.shape[0]
        dw2 = (out1.T @ d_rawout2) / x_batch.shape[0]
        dw3 = (out2.T @ d_rawout3) / x_batch.shape[0]

        # накопленная скорость(размер шага) изменения весов и биас:
        velocity_w1 = velocity_w1 * momentum - learning_rate * dw1
        velocity_w2 = velocity_w2 * momentum - learning_rate * dw2
        velocity_w3 = velocity_w3 * momentum - learning_rate * dw3
        velocity_bias1 = velocity_bias1 * momentum - learning_rate * d_rawout1.mean(axis=0)
        velocity_bias2 = velocity_bias2 * momentum - learning_rate* d_rawout2.mean(axis=0)
        velocity_bias3 = velocity_bias3 * momentum - learning_rate* d_rawout3.mean(axis=0)

        # обновление весов и биас с учетом направления векторов:
        w1 = w1 + velocity_w1
        w2 = w2 + velocity_w2
        w3 = w3 + velocity_w3
        bias1 = bias1 + velocity_bias1
        bias2 = bias2 + velocity_bias2
        bias3 = bias3 + velocity_bias3

        correct += true_num(out3,y_batch)
    print(f'{correct/469}%')

# сохранение весов и биасов:
np.save("w1.npy", w1)
np.save("w2.npy", w2)
np.save("w3.npy", w3)
np.save("bias1.npy", bias1)
np.save("bias2.npy", bias2)
np.save("bias3.npy", bias3)

# загрузка весов и биасов:
w1 = np.load("w1.npy")
w2 = np.load("w2.npy")
w3 = np.load("w3.npy")
bias1 = np.load("bias1.npy")
bias2 = np.load("bias2.npy")
bias3 = np.load("bias3.npy")

# тест
out1, out2, out3, rawout1, rawout2, rawout3 = forward(x_test, w1, bias1, w2, bias2, w3, bias3)
print(f'{true_num(out3,y_test)}%')