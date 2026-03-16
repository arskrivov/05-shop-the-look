import argparse
import logging
import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
import pin_util
import input_pipeline
import models


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_file', required=True, help='Input catalog json file.')
    parser.add_argument('--image_dir', required=True, help='Directory containing downloaded images.')
    parser.add_argument('--out_dir', default='embeddings', help='Output directory.')
    parser.add_argument('--output_size', type=int, default=64, help='Embedding dimension.')
    parser.add_argument('--model_name', required=True, help='Path to saved model weights.')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size.')
    return parser.parse_args()


class EmbedDataset(Dataset):
    def __init__(self, image_paths):
        self.image_paths = image_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        return path, input_pipeline.process_image(path)


def embed_images(model_fn, dataloader, device, batch_size, label):
    """Run all images through model_fn, return a {path: embedding_list} dict."""
    result = {}
    with torch.no_grad():
        for count, (paths, images) in enumerate(dataloader):
            images = images.to(device)
            embeddings = model_fn(images)
            for path, embedding in zip(paths, embeddings):
                result[path] = embedding.cpu().tolist()
            if count % 100 == 0:
                logging.info("Created %d %s embeddings", count * batch_size, label)
    return result


def main(args):
    device = torch.device(
        'cuda' if torch.cuda.is_available() else
        'mps' if torch.backends.mps.is_available() else
        'cpu'
    )

    scene_product = pin_util.get_valid_scene_product(args.image_dir, args.input_file)
    logging.info("Found %d valid scene-product pairs.", len(scene_product))

    # Deduplicate so we don't embed the same image twice
    unique_scenes   = list(set(x[0] for x in scene_product))
    unique_products = list(set(x[1] for x in scene_product))
    logging.info("Unique scenes: %d, unique products: %d", len(unique_scenes), len(unique_products))

    os.makedirs(args.out_dir, exist_ok=True)

    model = models.STLModel(output_size=args.output_size).to(device)
    model.load_state_dict(torch.load(args.model_name, map_location=device))
    model.eval()

    scene_ds   = DataLoader(EmbedDataset(unique_scenes),   batch_size=args.batch_size, num_workers=4)
    product_ds = DataLoader(EmbedDataset(unique_products), batch_size=args.batch_size, num_workers=4)

    scene_dict   = embed_images(model.get_scene_embedding,   scene_ds,   device, args.batch_size, 'scene')
    product_dict = embed_images(model.get_product_embedding, product_ds, device, args.batch_size, 'product')

    with open(os.path.join(args.out_dir, 'scene_embed.json'), 'w') as f:
        json.dump(scene_dict, f)
    with open(os.path.join(args.out_dir, 'product_embed.json'), 'w') as f:
        json.dump(product_dict, f)

    logging.info("Saved embeddings to %s", args.out_dir)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main(parse_args())
