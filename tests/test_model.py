import torch
from model import DynamicMLP

def test_model_creation_default():
    """Проверяет, что модель создается с параметрами по умолчанию."""
    model = DynamicMLP()
    assert isinstance(model, torch.nn.Module)

def test_model_output_shape():
    """Проверяет, что на выходе получается тензор правильной формы (batch, 10)."""
    model = DynamicMLP()
    # Создаем фейковый батч из 4 изображений 28x28
    dummy_input = torch.randn(4, 1, 28, 28) 
    output = model(dummy_input)
    assert output.shape == (4, 10)

def test_model_different_layers():
    """Проверяет, что модель работает с разным числом скрытых слоев."""
    for num_layers in [1, 2, 3]:
        model = DynamicMLP(num_layers=num_layers)
        dummy_input = torch.randn(2, 1, 28, 28)
        output = model(dummy_input)
        assert output.shape == (2, 10)

def test_model_different_hidden_sizes():
    """Проверяет, что модель работает с разным числом нейронов."""
    for hidden_size in [16, 64, 256]:
        model = DynamicMLP(hidden_size=hidden_size)
        dummy_input = torch.randn(2, 1, 28, 28)
        output = model(dummy_input)
        assert output.shape == (2, 10)