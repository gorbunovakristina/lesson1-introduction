import torch
import time

if torch.cuda.is_available():
  print('GPU доступен:', torch.cuda.get_device_name(0))
else:
  print('GPU недоступен. Работаем на CPU')

print('--- Создание тензоров ---')

x = torch.rand(64, 1024, 1024)
y = torch.rand(128, 512, 512)
z = torch.rand(256, 256, 256)

print(f'x: форма {x.shape}, тип данных {x.dtype}')
print(f'y: форма {y.shape}, тип данных {y.dtype}')
print(f'z: форма {z.shape}, тип данных {z.dtype}')

def apply_operation(tensor, operation_name):
    """Применяет заданную операцию к тензору и возвращает результат."""
    if operation_name == 'Матричное умножение':
        return torch.matmul(tensor, tensor)
    elif operation_name == 'Сложение':
        return tensor + tensor
    elif operation_name == 'Поэлементное умножение':
        return tensor * tensor
    elif operation_name == 'Транспонирование':
        return tensor.transpose(-2, -1)
    elif operation_name == 'Сумма элементов':
        return tensor.sum()
    else:
        raise ValueError(f'Неизвестная операция: {operation_name}')

def measure_time(tensor, operation_name, repeats=3):
    if repeats <= 0:
        raise ValueError('Количество повторений должно быть больше нуля')
    if tensor.ndim != 3:
        raise ValueError('Тензор должен быть трехмерным')
    if not tensor.is_floating_point():
        raise TypeError('Тензор должен содержать вещественные числа')

    _ = apply_operation(tensor, operation_name)

    if tensor.device.type == 'cpu':
        start = time.time()
        for _ in range(repeats):
            _ = apply_operation(tensor, operation_name)
        return (time.time() - start) * 1000 / repeats
    
    else:
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(repeats):
            _ = apply_operation(tensor, operation_name)
        end_event.record()
        
        torch.cuda.synchronize()
        return start_event.elapsed_time(end_event) / repeats

repeats = 3
tensors = [x, y, z]
tensor_names = ['x (64×1024×1024)', 'y (128×512×512)', 'z (256×256×256)']
operations = ['Матричное умножение', 'Сложение', 'Поэлементное умножение',
              'Транспонирование', 'Сумма элементов']

cpu_results, gpu_results = {}, {}

print('--- Измерение производительности CPU ---')

for name, tensor in zip(tensor_names, tensors):
    cpu_results[name] = [measure_time(tensor, op, repeats) for op in operations]

if torch.cuda.is_available():
    print('\n--- Измерение производительности GPU ---')
    for name, tensor in zip(tensor_names, tensors):
        tensor_gpu = tensor.to('cuda')
        gpu_results[name] = [measure_time(tensor_gpu, op, repeats) for op in operations]
        
        del tensor_gpu
        torch.cuda.empty_cache()
else:
    print('GPU недоступен. Измерения на GPU пропущены.')

print('\n--- Сравнение CPU и GPU ---')
for name in tensor_names:
    print(f'\nТензор: {name}')
    print(f'{"Операция":<25} | {"CPU (мс)":>10} | {"GPU (мс)":>10} | {"Ускорение":>10}')
    print('-' * 65)
    for i, op in enumerate(operations):
        cpu_time = cpu_results[name][i]
        if torch.cuda.is_available():
            gpu_time = gpu_results[name][i]
            speedup = f'{cpu_time / gpu_time:.2f}x' if gpu_time > 0 else 'N/A'
            print(f'{op:<25} | {cpu_time:>10.3f} | {gpu_time:>10.3f} | {speedup:>10}')
        else:
            print(f'{op:<25} | {cpu_time:>10.3f} | {"—":>10} | {"—":>10}')

print('--- Валидация и тестирование ---')

assert x.shape == (64, 1024, 1024) and x.dtype == torch.float32
assert y.shape == (128, 512, 512) and y.dtype == torch.float32
assert z.shape == (256, 256, 256) and z.dtype == torch.float32

assert len(cpu_results) == 3
assert all(len(v) == 5 for v in cpu_results.values())

# Проверка логики операций на малом контрольном тензоре
test_t = torch.tensor([[[1., 2.], [3., 4.]]])
assert torch.equal(apply_operation(test_t, 'Сложение'), test_t + test_t)
assert torch.equal(apply_operation(test_t, 'Транспонирование'), test_t.transpose(-2, -1))
assert apply_operation(test_t, 'Сумма элементов').item() == 10.0

# Проверка корректности функции замера времени
test_time = measure_time(test_t, 'Сложение', repeats=1)
assert test_time >= 0

print('Все проверки успешно пройдены')