from typing import Sequence, Tuple
import argparse
import logging
import os
import random
import torch
import wandb
import numpy as np
from torch.utils.data import DataLoader
import input_pipeline
import models
import pin_util


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", default="pinterest/STL-Dataset/fashion.json")
    parser.add_argument("--image_dir", default="artifacts/shop_the_look:v1")
    parser.add_argument("--num_neg", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--regularization", type=float, default=0.1)
    parser.add_argument("--output_size", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--log_every_steps", type=int, default=100)
    parser.add_argument("--eval_every_steps", type=int, default=500)
    parser.add_argument("--checkpoint_every_steps", type=int, default=100000)
    parser.add_argument("--max_steps", type=int, default=30000)
    parser.add_argument("--work_dir", default="/tmp")
    parser.add_argument("--model_name", default="pinterest_stl_model")
    parser.add_argument("--restore_checkpoint", action="store_true")
    parser.add_argument("--patience", type=int, default=5, help="Stop after this many evals with no improvement.")
    return parser.parse_args()



def generate_triplets(
        scene_product: Sequence[Tuple[str, str]],
        num_neg: int
        ) -> Sequence[Tuple[str,str,str]]:

    count = len(scene_product)
    train = []
    test = []
    random.seed(0)
    for i in range(count):
        scene, pos = scene_product[i]
        is_test = i % 10 == 0
        neg_indices = [random.randint(0, count-2) for _ in range(num_neg)]
        for neg_index in neg_indices:
            _, neg = scene_product[neg_index]
            if is_test:
                test.append((scene, pos, neg))
            else:
                train.append((scene, pos, neg))
    return train, test

def shuffle_array(x):
    result = list(x)
    random.shuffle(result)
    return result

def train_step(model, optimizer, scene, pos_product, neg_product, 
               regularization):
    model.train()
    optimizer.zero_grad()

    pos_score, neg_score, scene_embed, pos_embed, neg_embed = model(
        scene, pos_product, neg_product)
    triplet_loss = torch.relu(neg_score - pos_score +1).mean()


    def reg_fn(embed):
        return torch.relu(embed.norm(dim=-1) - 1.0)
    
    reg_loss = (reg_fn(scene_embed) + reg_fn(pos_embed) + reg_fn(neg_embed)).sum()

    loss = (triplet_loss + regularization * reg_loss) / scene.size(0)

    loss.backward()
    optimizer.step()

    return loss.item()

def eval_step(model, scene, pos_product, neg_product):
    model.eval()
    with torch.no_grad():
        pos_score, neg_score, _, _, _ = model(
            scene, pos_product, neg_product)
    return pos_score, neg_score

def main():
    args = parse_args()

    config = {
        "learning_rate": args.learning_rate,
        "regularization": args.regularization,
        "output_size": args.output_size
    }
    run = wandb.init(
        config=config,
        project="recsys-pinterest-pytorch"
    )

    device = torch.device(
        'cuda' if torch.cuda.is_available() else
        'mps' if torch.backends.mps.is_available() else
        'cpu'
    )
    print(f"Using device: {device}")

    logging.info("Image dir %s, input file %s", args.image_dir, args.input_file)
    scene_product = pin_util.get_valid_scene_product(args.image_dir, args.input_file)
    logging.info("Found %d valid scene product pairs." % len(scene_product))

    train, test = generate_triplets(scene_product, args.num_neg)
    num_train = len(train)
    num_test = len(test)
    logging.info("Generated %d training triplets and %d test triplets.", num_train, num_test)

    #Random shuffle the training/test data
    train = shuffle_array(train)
    train = np.array(train)
    test = shuffle_array(test)
    test = np.array(test)


    train_ds = DataLoader(input_pipeline.TripletDataset(train), batch_size=args.batch_size, shuffle=True, num_workers=4)
    test_ds  = DataLoader(input_pipeline.TripletDataset(test),  batch_size=args.batch_size, shuffle=True, num_workers=4)

    stl = models.STLModel(output_size=wandb.config.output_size).to(device)
    optimizer = torch.optim.Adam(stl.parameters(), lr=wandb.config.learning_rate)

    init_step = 0
    if args.restore_checkpoint:
        checkpoint_path = os.path.join(args.work_dir, args.model_name + ".pt")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        stl.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        init_step = checkpoint["step"]
        logging.info("Restored checkpoint from step %d", init_step)

    train_it = iter(train_ds)
    test_it = iter(test_ds)
    losses = []
    eval_steps = len(test_ds)
    best_eval_loss = float("inf")
    patience_counter = 0
    logging.info("Starting at step %d", init_step)

    for i in range(init_step, args.max_steps + 1):
        try:
            (_, scene), (_, pos_product), (_, neg_product) = next(train_it)
        except StopIteration:
            train_it = iter(train_ds)
            (_, scene), (_, pos_product), (_, neg_product) = next(train_it)
        scene = scene.to(device)
        pos_product = pos_product.to(device)
        neg_product = neg_product.to(device)

        loss = train_step(stl, optimizer, scene, pos_product, neg_product,
                          wandb.config.regularization)
        losses.append(loss)

        if i % args.checkpoint_every_steps == 0 and i > 0:
            checkpoint_path = os.path.join(args.work_dir, args.model_name + ".pt")
            torch.save({
                "model": stl.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": i,
            }, checkpoint_path)
            logging.info("Saved checkpoint at step %d", i)

        metrics = {"step": i}

        if i % args.eval_every_steps == 0 and i > 0:
            eval_losses = []
            test_it = iter(test_ds)
            for _ in range(eval_steps):
                (_, escene), (_, epos), (_, eneg) = next(test_it)
                escene = escene.to(device)
                epos = epos.to(device)
                eneg = eneg.to(device)
                pos_score, neg_score = eval_step(stl, escene, epos, eneg)
                eval_losses.append(torch.relu(neg_score - pos_score + 1).mean().item())
            eval_loss = np.mean(eval_losses) / args.batch_size
            metrics["eval_loss"] = eval_loss
            if eval_loss < best_eval_loss:
                best_eval_loss = eval_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    logging.info("Early stopping at step %d (no improvement for %d evals)", i, args.patience)
                    break

        if i % args.log_every_steps == 0 and i > 0:
            mean_loss = np.mean(losses)
            losses = []
            metrics["train_loss"] = mean_loss
            wandb.log(metrics)
            logging.info(metrics)

    logging.info("Saving model as %s", args.model_name)
    artifact = wandb.Artifact(
        name=args.model_name,
        metadata={"output_size": wandb.config.output_size},
        type="model"
    )
    with artifact.new_file(args.model_name + ".pt", "wb") as f:
        torch.save(stl.state_dict(), f)
    run.log_artifact(artifact)


if __name__ == "__main__":
    main()
