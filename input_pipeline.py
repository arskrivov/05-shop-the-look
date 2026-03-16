from torch.utils.data import Dataset
from torchvision.io import read_image, ImageReadMode
from torchvision import transforms
from typing import Sequence, Tuple


def normalize_image(image):
    # scale from [0, 255] uint8 to [-0.5, 0.5] float
    image = image.float()
    return image / 255.0 - 0.5


def process_image(path):
    image = read_image(path, ImageReadMode.RGB)
    image = transforms.Resize((224, 224))(image)
    return normalize_image(image)


def process_image_with_id(path):
    return path, process_image(path)


def process_triplet(x):
    return (
        process_image_with_id(x[0]),
        process_image_with_id(x[1]),
        process_image_with_id(x[2]),
    )


class TripletDataset(Dataset):
    def __init__(self, triplets: Sequence[Tuple[str, str, str]]):
        self.triplets = triplets

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        return process_triplet(self.triplets[idx])
