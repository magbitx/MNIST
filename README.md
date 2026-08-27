учебный проект. реализация только на numpy для понимания механики.
Архитектура: 784 → 128 → 64 → 10, ReLU на скрытых слоях, softmax на выходе.
forward pass, backward pass с ручным выводом градиентов, momentum, mini-batch обучение.
точность ~98.9% train / ~97.7% test с momentum=0.95"
