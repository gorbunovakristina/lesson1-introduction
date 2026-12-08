import torch
# Создайте тензоры x, y, z с requires_grad=True
x = torch.rand(1, requires_grad=True)
y = torch.rand(1, requires_grad=True)
z = torch.rand(1, requires_grad=True)
# Вычислите функцию: f(x,y,z) = x^2 + y^2 + z^2 + 2*x*y*z
f = x ** 2 + y ** 2 + z ** 2 + 2 * x * y * z
# Найдите градиенты по всем переменным
f.backward()
print(x.grad)
print(y.grad)
print(z.grad)

# Проверьте результат аналитически
# Вычисляем градиенты аналитически
grad_x = 2 * x + 2 * y * z
grad_y = 2 * y + 2 * x * z
grad_z = 2 * z + 2 * x * y

print('Градиент x:', x.grad)
print('Аналитический градиент x:', grad_x)

print('Градиент y:', y.grad)
print('Аналитический градиент y:', grad_y)

print('Градиент z:', z.grad)
print('Аналитический градиент z:', grad_z)

# Проверяем совпадение результатов
assert torch.allclose(x.grad, grad_x)
assert torch.allclose(y.grad, grad_y)
assert torch.allclose(z.grad, grad_z)

print('Все градиенты совпадают!')

# Реализуйте функцию MSE (Mean Squared Error):
torch.manual_seed(42)
x_data = torch.randn(100)

# MSE = (1/n) * Σ(y_pred - y_true)^2
# где y_pred = w * x + b (линейная функция)
# Найдите градиенты по w и b
w_true = 2.5
b_true = 1.0

y_true = w_true * x_data + b_true + 0.1 * torch.randn(100)
w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

y_pred = w * x_data + b

mse = torch.mean((y_pred - y_true) ** 2)

mse.backward()

print('MSE:', mse.item())
print('Градиент w:', w.grad.item())
print('Градиент b:', b.grad.item())

# Реализуйте составную функцию: f(x) = sin(x^2 + 1)
# Найдите градиент df/dx
# Проверьте результат с помощью torch.autograd.grad
# Создаём тензор
x_data_1 = torch.tensor(2.0, requires_grad=True)

f = torch.sin(x_data_1 ** 2 + 1)

grad = torch.autograd.grad(f, x_data_1)

print('Значение функции:', f.item())
print('Градиент:', grad[0].item())

grad_analytical = torch.cos(x_data_1 ** 2 + 1) * 2 * x_data_1

assert torch.allclose(grad[0], grad_analytical)

print('Аналитический градиент:', grad_analytical.item())