MNIST на pytorch.
Архитектура:
Dropout(0.2) → Conv2d(1→64, kernel=3) → MaxPool(2) →
Dropout(0.2) → Conv2d(64→16, kernel=3) → MaxPool(2) →
Dropout(0.2) → Conv2d(16→16, kernel=3) → Flatten →
Dropout(0.2) → Linear(144→10).
Инструменты — PyTorch, torchvision, CUDA.
Результаты — +-98.5% с CNN + dropout + Adam.
