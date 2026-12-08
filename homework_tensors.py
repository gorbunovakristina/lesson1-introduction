import torch
import torch

# Создайте следующие тензоры:
print('--- Создание тензоров ---')
# - Тензор размером 3x4, заполненный случайными числами от 0 до 1
x_1 = torch.rand(3, 4)
print(f'x_1 (3x4):\n{x_1}')

# - Тензор размером 2x3x4, заполненный нулями
x_2 = torch.zeros(2, 3, 4)
print(f'x_2 (2x3x4):\n{x_2}')

# - Тензор размером 5x5, заполненный единицами
x_3 = torch.ones(5, 5)
print(f'x_3 (5x5):\n{x_3}')

# - Тензор размером 4x4 с числами от 0 до 15 (используйте reshape)
x_4 = torch.arange(16)
x_4 = x_4.reshape(4, 4)
print(f'x_4 (4x4):\n{x_4}')

print('\n--- Операции с тензорами ---')
# Дано: тензор A размером 3x4 и тензор B размером 4x3
A = torch.randint(1, 5, (3, 4))
B = torch.randint(5, 9, (4, 3))

if A.ndim != 2 or B.ndim != 2:
    raise ValueError('A и B должны быть двумерными тензорами')

if A.shape != (3, 4) or B.shape != (4, 3):
    raise ValueError('Неверные размеры тензоров A или B')

if A.dtype != B.dtype:
    raise TypeError('Тензоры A и B должны иметь одинаковый тип данных')

if A.device != B.device:
    raise ValueError('Тензоры A и B должны находиться на одном устройстве')

print(f'A:\n{A}')
print(f'B:\n{B}')
# Выполните:
# - Транспонирование тензора A
A_transpose = A.T
print(f'A.T:\n{A_transpose}')

# - Матричное умножение A и B
multiplication_1 = A @ B
print(f'A @ B:\n{multiplication_1}')

# - Поэлементное умножение A и транспонированного B
multiplication_2 = A * B.T
print(f'A * B.T:\n{multiplication_2}')

# - Вычислите сумму всех элементов тензора A
total = A.sum()
print(f'Сумма элементов A: {total}')

print('\n--- Индексация и срезы ---')
# Создайте тензор размером 5x5x5
x_5 = torch.arange(125)
x_5 = x_5.reshape(5, 5, 5)
print(f'Матрица размером 5x5: {x_5}')

# Извлеките:
# - Первую строку
first_string = x_5[0, 0, :]
print(f'Первая строка: {first_string}')

# - Последний столбец
last_column = x_5[:, :, -1]
print(f'Последний столбец: {last_column}')

# - Подматрицу размером 2x2 из центра тензора
center_matrix = x_5[2, 1:3, 1:3]
print(f'Центральная подматрица 2x2:\n{center_matrix}')

# - Все элементы с четными индексами
even = x_5[:, ::2, ::2]
print(f'Элементы с четными индексами:\n{even}')

print('\n--- Изменение форм тензора ---')
# Создайте тензор размером 24 элемента
# Преобразуйте его в формы:
x_6 = torch.arange(24)
print(f'Исходный тензор:\n{x_6}')

# - 2x12
x_7 = x_6.reshape(2, 12)
print(f'Форма 2x12:\n{x_7}')

# - 3x8
x_8 = x_6.reshape(3, 8)
print(f'Форма 3x8:\n{x_8}')

# - 4x6
x_9 = x_6.reshape(4, 6)
print(f'Форма 4x6:\n{x_9}')

# - 2x3x4
x_10 = x_6.reshape(2, 3, 4)
print(f'Форма 2x3x4:\n{x_10}')

# - 2x2x2x3
x_11 = x_6.reshape(2, 2, 2, 3)
print(f'Форма 2x2x2x3:\n{x_11}')


# Проверяем создание тензоров
assert x_1.shape == (3, 4)
assert x_1.dtype == torch.float32
assert torch.all((x_1 >= 0) & (x_1 < 1)).item()

assert x_2.shape == (2, 3, 4)
assert torch.all(x_2 == 0).item()

assert x_3.shape == (5, 5)
assert torch.all(x_3 == 1).item()

assert x_4.shape == (4, 4)
assert torch.equal(x_4, torch.arange(16).reshape(4, 4))


# Проверяем операции с тензорами
assert A_transpose.shape == (4, 3)
assert torch.equal(A_transpose, A.T)

assert multiplication_1.shape == (3, 3)
assert torch.equal(multiplication_1, A @ B)

assert multiplication_2.shape == (3, 4)
assert torch.equal(multiplication_2, A * B.T)

assert total.item() == A.sum().item()


# Проверяем индексацию и срезы
assert first_string.shape == (5,)
assert torch.equal(first_string, x_5[0, 0, :])

assert last_column.shape == (5, 5)
assert torch.equal(last_column, x_5[:, :, -1])

assert center_matrix.shape == (2, 2)
assert torch.equal(
    center_matrix,
    torch.tensor([[56, 57], [61, 62]])
)


# Проверяем изменение форм тензора
assert x_7.shape == (2, 12)
assert x_8.shape == (3, 8)
assert x_9.shape == (4, 6)
assert x_10.shape == (2, 3, 4)
assert x_11.shape == (2, 2, 2, 3)


# Проверяем количество элементов
assert x_7.numel() == 24
assert x_8.numel() == 24
assert x_9.numel() == 24
assert x_10.numel() == 24
assert x_11.numel() == 24


print('Все тесты успешно пройдены.')