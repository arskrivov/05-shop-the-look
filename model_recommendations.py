import json
import os
import argparse
import torch
import pin_util


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--product_embed", required=True, help="Product embedding json.")
    parser.add_argument("--scene_embed", required=True, help="Scene embedding json.")
    parser.add_argument("--top_k", type=int, default=3, help="Number of top scoring products to return per scene.")
    parser.add_argument("--output_dir", default="recommendations", help="Location to write output.")
    parser.add_argument("--max_results", type=int, default=100, help="Max scenes to score.")
    return parser.parse_args()


def find_top_k(scene_embedding, product_embeddings, k):
    # dot product between scene and every product embedding
    scores = (scene_embedding * product_embeddings).sum(dim=-1)
    return torch.topk(scores, k)


def local_file_to_pin_url(filename):
    key = filename.split("/")[-1].split(".")[0]
    url = pin_util.key_to_url(key)
    return '<img src="%s">' % url


def save_results(filename, scene_key, top_scores, top_indices, index_to_key):
    with open(filename, "w") as f:
        f.write("<HTML>\n")
        f.write("Nearest neighbors to %s<br>\n" % local_file_to_pin_url(scene_key))
        for rank, (score, idx) in enumerate(zip(top_scores, top_indices), start=1):
            product_key = index_to_key[idx.item()]
            f.write("Rank %d Score %f<br>%s<br>\n" % (rank, score.item(), local_file_to_pin_url(product_key)))
        f.write("</HTML>\n")


def main(args):
    with open(args.product_embed, "r") as f:
        product_dict = json.load(f)
    with open(args.scene_embed, "r") as f:
        scene_dict = json.load(f)

    # Stack all product embeddings into a matrix for batch dot product scoring
    index_to_key = {}
    product_embeddings = []
    for index, (key, vec) in enumerate(product_dict.items()):
        index_to_key[index] = key
        product_embeddings.append(torch.tensor(vec))
    product_embeddings = torch.stack(product_embeddings, dim=0)

    os.makedirs(args.output_dir, exist_ok=True)

    for index, (scene_key, scene_vec) in enumerate(scene_dict.items()):
        scene_embed = torch.tensor(scene_vec).unsqueeze(0)
        top_k_result = find_top_k(scene_embed, product_embeddings, args.top_k)
        filename = os.path.join(args.output_dir, "%05d.html" % index)
        save_results(filename, scene_key, top_k_result.values, top_k_result.indices, index_to_key)
        if index >= args.max_results:
            break


if __name__ == "__main__":
    main(parse_args())
