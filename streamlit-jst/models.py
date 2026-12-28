"""Model klasifikasi citra 28 × 28 dan konfigurasi arsitekturnya."""

from dataclasses import dataclass

from torch import nn

IMAGE_SIZE = 28
PIXELS = IMAGE_SIZE ** 2
HIDDEN_UNITS = 64
CNN_FILTERS = (16, 32)
CONV_SIZE = IMAGE_SIZE // 2
POOLED_SIZE = CONV_SIZE // 2

ACTIVATIONS = {"ReLU": nn.ReLU, "Tanh": nn.Tanh, "Sigmoid": nn.Sigmoid}
MODEL_ACTIVATIONS = {
    "MLP": tuple(ACTIVATIONS),
    "CNN": tuple(ACTIVATIONS),
    "Simple RNN": ("Tanh", "ReLU"),
    "LSTM": ("Tanh",),
}

RECURRENT_ARCHITECTURES = ("Simple RNN", "LSTM")


@dataclass(frozen=True)
class ModelSpec:
    architecture: str
    widths: tuple[int, ...]
    activation: str

    def __post_init__(self):
        object.__setattr__(self, "widths", tuple(self.widths))
        if self.activation not in MODEL_ACTIVATIONS.get(self.architecture, ()):
            raise ValueError("Aktivasi tidak tersedia untuk arsitektur yang dipilih.")
        if not self.widths or any(not isinstance(width, int) or width < 1 for width in self.widths):
            raise ValueError("Isi jumlah unit yang positif untuk setiap hidden layer.")
        if self.architecture in RECURRENT_ARCHITECTURES and len(set(self.widths)) != 1:
            raise ValueError("Semua layer rekuren memakai jumlah unit yang sama.")


DEFAULT_MODELS = {
    "MLP": ModelSpec("MLP", (HIDDEN_UNITS,), "ReLU"),
    "CNN": ModelSpec("CNN", CNN_FILTERS, "ReLU"),
    "Simple RNN": ModelSpec("Simple RNN", (HIDDEN_UNITS,), "Tanh"),
    "LSTM": ModelSpec("LSTM", (HIDDEN_UNITS,), "Tanh"),
}


class ImageClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, features):
        return self.softmax(self.logits(features))


class MNISTMLP(ImageClassifier):
    def __init__(self, num_classes=10, widths=(HIDDEN_UNITS,), activation="ReLU"):
        super().__init__()
        # Nama hidden dan output mempertahankan kompatibilitas checkpoint Samuel.
        self.hidden = nn.Linear(PIXELS, widths[0])
        self.activation = ACTIVATIONS[activation]()
        self.additional = nn.Sequential(*(
            layer
            for inputs, outputs in zip(widths, widths[1:])
            for layer in (nn.Linear(inputs, outputs), ACTIVATIONS[activation]())
        ))
        self.output = nn.Linear(widths[-1], num_classes)

    def logits(self, features):
        return self.output(self.additional(self.activation(self.hidden(features))))


class ImageCNN(ImageClassifier):
    def __init__(self, num_classes, widths=CNN_FILTERS, activation="ReLU"):
        super().__init__()
        blocks = [nn.Conv2d(1, widths[0], kernel_size=3, stride=2, padding=1),
                  ACTIVATIONS[activation](), nn.MaxPool2d(2)]
        for inputs, outputs in zip(widths, widths[1:]):
            blocks.extend((nn.Conv2d(inputs, outputs, kernel_size=3, padding=1),
                           ACTIVATIONS[activation]()))
        self.features = nn.Sequential(*blocks, nn.Flatten())
        self.output = nn.Linear(widths[-1] * POOLED_SIZE ** 2, num_classes)

    def logits(self, features):
        return self.output(self.features(features.reshape(-1, 1, IMAGE_SIZE, IMAGE_SIZE)))


class ImageRNN(ImageClassifier):
    def __init__(self, num_classes, widths=(HIDDEN_UNITS,), activation="Tanh"):
        super().__init__()
        self.hidden = nn.RNN(IMAGE_SIZE, widths[0], num_layers=len(widths),
                             nonlinearity=activation.lower(), batch_first=True)
        self.output = nn.Linear(widths[-1], num_classes)

    def logits(self, features):
        _, hidden = self.hidden(features.reshape(-1, IMAGE_SIZE, IMAGE_SIZE))
        return self.output(hidden[-1])


class ImageLSTM(ImageClassifier):
    def __init__(self, num_classes, widths=(HIDDEN_UNITS,), activation="Tanh"):
        super().__init__()
        self.hidden = nn.LSTM(IMAGE_SIZE, widths[0], num_layers=len(widths), batch_first=True)
        self.output = nn.Linear(widths[-1], num_classes)

    def logits(self, features):
        _, (hidden, _) = self.hidden(features.reshape(-1, IMAGE_SIZE, IMAGE_SIZE))
        return self.output(hidden[-1])


ARCHITECTURES = {"MLP": MNISTMLP, "CNN": ImageCNN, "Simple RNN": ImageRNN, "LSTM": ImageLSTM}


def build_model(spec, num_classes):
    return ARCHITECTURES[spec.architecture](num_classes, spec.widths, spec.activation)
