import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

from model import DynamicMLP

plt.rcParams['font.family'] = 'Times New Roman'
font_title = {'family': 'Times New Roman', 'style': 'italic', 'fontweight': 'bold', 'fontsize': 16}
font_labels = {'family': 'Times New Roman', 'style': 'italic', 'fontweight': 'bold', 'fontsize': 14}

# Настройка устройства
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используется устройство: {device}")

# Загрузка данных
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_data = datasets.MNIST(root='data', train=True, download=True, transform=transform)
test_data = datasets.MNIST(root='data', train=False, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000, shuffle=False)

def train_epoch(model, optimizer, loss_fn):
    model.train()
    total_loss = 0
    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        pred = model(X)
        loss = loss_fn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)

def evaluate(model, loss_fn):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
            total += len(y)
    return test_loss / len(test_loader), correct / total

def main():
    os.makedirs("results", exist_ok=True)
    
    best_config = {'hidden_size': 256, 'num_layers': 3, 'lr': 0.0001}
    epochs = 5
    
    print(f"--- Обучение модели с Dropout и BatchNorm ---")
    model = DynamicMLP(hidden_size=best_config['hidden_size'], 
                       num_layers=best_config['num_layers']).to(device)
    optimizer = optim.Adam(model.parameters(), lr=best_config['lr'])
    loss_fn = nn.CrossEntropyLoss()
    
    train_losses, test_losses, accuracies = [], [], []
    
    for epoch in range(epochs):
        train_loss = train_epoch(model, optimizer, loss_fn)
        test_loss, accuracy = evaluate(model, loss_fn)
        
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        accuracies.append(accuracy * 100)
        
        print(f"Эпоха {epoch+1:2d}/{epochs} | Train Loss: {train_loss:.4f} | Test Loss: {test_loss:.4f} | Accuracy: {accuracy*100:.2f}%")

    torch.save(model.state_dict(), "results/final_model_weights.pth")

    # --- 1. ГРАФИКИ ОБУЧЕНИЯ ---
    plt.close('all')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(range(1, epochs+1), train_losses, label='Ошибка на обучении', color='#0077be', marker='o', linewidth=2)
    ax1.plot(range(1, epochs+1), test_losses, label='Ошибка на тесте', color='#d62728', marker='s', linestyle='--', linewidth=2)
    ax1.set_xlabel("Эпоха", fontdict=font_labels)
    ax1.set_ylabel("Значение функции потерь", fontdict=font_labels)
    ax1.set_title("Динамика функции потерь", fontdict=font_title, pad=15)
    ax1.grid(True, alpha=0.3)
    ax1.legend(prop={'family': 'Times New Roman', 'style': 'italic'})
    
    ax2.plot(range(1, epochs+1), accuracies, label='Точность', color='#2ca02c', marker='^', linewidth=2)
    ax2.set_xlabel("Эпоха", fontdict=font_labels)
    ax2.set_ylabel("Точность на тесте (%)", fontdict=font_labels)
    ax2.set_title("Рост точности классификации", fontdict=font_title, pad=15)
    ax2.grid(True, alpha=0.3)
    ax2.legend(prop={'family': 'Times New Roman', 'style': 'italic'})
    
    plt.tight_layout()
    fig.savefig("results/training_curves.png", dpi=200)
    plt.close(fig)

    # --- 2. МАТРИЦА ОШИБОК (В ПРОЦЕНТАХ) ---
    print("\nСтроим матрицу ошибок и примеры предсказаний...")
    model.eval()
    
    all_preds, all_targets = [], []
    images_sample, preds_sample, targets_sample = [], [], []
    
    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            preds = model(X)
            preds_classes = preds.argmax(1)
            
            all_preds.extend(preds_classes.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            
            if len(images_sample) < 10:
                for i in range(len(X)):
                    if len(images_sample) < 10:
                        images_sample.append(X[i].cpu().squeeze().numpy())
                        preds_sample.append(preds_classes[i].item())
                        targets_sample.append(y[i].item())
            
    matrix = np.zeros((10, 10), dtype=float)
    for t, p in zip(all_targets, all_preds):
        matrix[t, p] += 1
        
    matrix_percent = np.zeros((10, 10), dtype=float)
    for i in range(10):
        row_sum = matrix[i].sum()
        matrix_percent[i] = (matrix[i] / row_sum) * 100
        
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(matrix_percent, cmap='Blues', vmin=0, vmax=2)
    
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Процент ответов (до 2%)", rotation=-90, va="bottom", fontdict=font_labels)
    
    ax.set_xticks(np.arange(10))
    ax.set_yticks(np.arange(10))
    ax.set_xlabel("Предсказанная цифра", fontdict=font_labels)
    ax.set_ylabel("Истинная цифра", fontdict=font_labels)
    ax.set_title("Матрица ошибок (%)", fontdict=font_title, pad=15)
    
    for i in range(10):
        for j in range(10):
            val = matrix_percent[i, j]
            color = "white" if val > 1.0 else "black"
            weight = "bold" if i == j else "normal"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", 
                    color=color, fontweight=weight, fontsize=11)
    
    plt.tight_layout()
    fig.savefig("results/confusion_matrix.png", dpi=200)
    plt.close(fig)
    
    # --- 3. ПРИМЕРЫ ПРЕДСКАЗАНИЙ (ИСПРАВЛЕННЫЕ ОТСТУПЫ) ---
    fig, axes = plt.subplots(2, 5, figsize=(16, 8)) # Увеличили высоту фигуры
    for i, ax in enumerate(axes.flat):
        ax.imshow(images_sample[i], cmap='gray')
        title_color = 'green' if preds_sample[i] == targets_sample[i] else 'red'
        ax.set_title(f"Истина: {targets_sample[i]}\nПредсказано: {preds_sample[i]}", 
                     color=title_color, fontdict={'family': 'Times New Roman', 'fontweight': 'bold', 'fontsize': 14})
        ax.axis('off')
        
    plt.suptitle("Примеры работы нейросети", fontdict=font_title, y=0.98)
    # Вручную задаем отступы: hspace - между строками, top - отступ сверху для suptitle
    fig.subplots_adjust(hspace=0.4, top=0.88) 
    
    fig.savefig("results/predictions_examples.png", dpi=200)
    plt.close(fig)

    print("Готово! Созданы 3 файла в папке results.")

if __name__ == "__main__":
    main()