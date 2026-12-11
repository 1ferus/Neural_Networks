import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import random
import time

from model import DynamicMLP

# Настройка устройства (CPU или GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используется устройство: {device}")

# Загрузка данных MNIST
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_data = datasets.MNIST(root='data', train=True, download=True, transform=transform)
test_data = datasets.MNIST(root='data', train=False, download=True, transform=transform)

# Разбиваем на батчи
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000, shuffle=False)

def train_one_epoch(model, optimizer, loss_fn):
    model.train()
    for batch, (X, y) in enumerate(train_loader):
        X, y = X.to(device), y.to(device)
        pred = model(X)
        loss = loss_fn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

def evaluate(model):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
            total += len(y)
    return correct / total

def search_architecture(num_iterations=5):
    print(f"--- Старт поиска архитектуры ({num_iterations} итераций) ---")
    best_acc = 0.0
    best_config = {}
    
    # Пространство поиска (гиперпараметры)
    hidden_sizes = [32, 64, 128, 256]
    layer_counts = [1, 2, 3]
    learning_rates = [1e-3, 1e-4]
    
    for i in range(num_iterations):
        # 1. Случайно выбираем конфигурацию
        h_size = random.choice(hidden_sizes)
        n_layers = random.choice(layer_counts)
        lr = random.choice(learning_rates)
        
        print(f"\n[Итерация {i+1}/{num_iterations}] Тестируем: Слоев={n_layers}, Нейронов={h_size}, LR={lr}")
        
        # 2. Создаем модель
        model = DynamicMLP(hidden_size=h_size, num_layers=n_layers).to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()
        
        # 3. Обучаем 1 эпоху (для скорости)
        start_time = time.time()
        train_one_epoch(model, optimizer, loss_fn)
        train_time = time.time() - start_time
        
        # 4. Оцениваем точность
        acc = evaluate(model)
        print(f"Результат: Accuracy = {acc*100:.2f}%, Время обучения = {train_time:.2f} сек.")
        
        # 5. Запоминаем лучшую модель
        if acc > best_acc:
            best_acc = acc
            best_config = {'hidden_size': h_size, 'num_layers': n_layers, 'lr': lr}
            print(">>> Это новый лучший результат! <<<")
            # Сохраняем веса лучшей модели
            torch.save(model.state_dict(), "best_model_weights.pth")
            
    print("\n--- ПОИСК ЗАВЕРШЕН ---")
    print(f"Лучшая архитектура: {best_config}")
    print(f"Лучшая точность: {best_acc*100:.2f}%")

if __name__ == "__main__":
    # Запускаем поиск на 5 итераций (для теста)
    search_architecture(num_iterations=5)