import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

training_data = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)
test_data = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)

batch_size = 64
train_dataloader = DataLoader(training_data,batch_size=batch_size)
test_dataloader = DataLoader(test_data, batch_size=batch_size)

device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu" #для использования gpu или cpu если нет gpu

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__() # сначала nn.Module потом своё 
        self.linear_relu_stack = nn.Sequential(
            nn.Dropout2d(0.2), #выключает нейрон с шансом 20%
            nn.Conv2d(1,64,3,1), # вход 1 канал, 64 на выход, видит и считает по картинкам 3х3(сжимает картингу в 3 раза), с шагом 1.
            nn.MaxPool2d(2), # сжимает выход в 2 раза
            nn.Dropout2d(0.2),
            nn.Conv2d(64,16,3,1),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            nn.Conv2d(16,16,3,1),
            nn.Flatten(), #переводит матрицу в вектор
            nn.Dropout(0.2),
            nn.Linear(144,10),
        )
    def forward(self, x):
        logits = self.linear_relu_stack(x) 
        return logits # сырой вывод до softmax
model = NeuralNetwork().to(device) # модель созданная по классу с переводом вычеслений на cuda

loss_fn = nn.CrossEntropyLoss() # loss
optimizer = torch.optim.Adam(model.parameters()) # learning rate
best_accuracy = 0

def train(data_loader, model, loss_fn, optimizer):
    size = len(data_loader.dataset)
    model.train()       # переключает модель в режим обучения
    for batch, (X,y) in enumerate(data_loader):
        X, y = X.to(device), y.to(device)

        # вычисление ошибки прогноза
        pred = model(X)
        loss = loss_fn(pred,y)

        # backpropogation
        loss.backward()
        optimizer.step() # обновление весов
        optimizer.zero_grad() # обнуляет градиенты весов 

        if batch % 100 == 0:
            loss, current = loss.item(), (batch+1) * len(X)
            print(f'loss: {loss:>7f} [{current:>5d}/{size:>5d}]') # вывод loss и кол-во пройденных батчей

def test(data_loader, model, loss_fn, best_accuracy):
    size = len(data_loader.dataset)
    num_batches = len(data_loader) #кол-во батчей
    model.eval()        # переключает модель в режим использования
    test_loss, correct = 0, 0
    with torch.no_grad(): # убирает градиенты
        for X, y in data_loader:
            X, y = X.to(device), y.to(device)
            pred = model(X) # forward
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    test_loss /= num_batches
    correct /= size
    print(f'Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n')
    if round(correct*100,1) > best_accuracy and t+1>5: # сохраняет лучшие результаты 
        best_accuracy = correct*100
        torch.save(model.state_dict(), "model.pth") # сохранение модели
        print("Saved Pytorch Model State to model.pth")
    return best_accuracy

epochs = 10
for t in range(epochs):
    print(f'Epoch {t+1}\n-------------------------------')
    train(train_dataloader, model, loss_fn,optimizer)
    best_accuracy = test(test_dataloader, model, loss_fn, best_accuracy)