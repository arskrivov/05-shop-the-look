# Shop the Look — Visual Recommender System

A visual recommender that learns to match **room scenes** with **furniture/decor products** using image embeddings. Given a scene photo, it retrieves the most visually compatible products.

Based on Chapter 5 of [*Building Recommendation Systems in Python and JAX*](https://www.oreilly.com/library/view/building-recommendation-systems/9781492097983/) by Hector Yee & Bryan Bischoff — adapted here for **PyTorch**.

---

## How it works

The model trains a twin-CNN architecture on (scene, positive product, negative product) triplets from the Pinterest Shop the Look dataset. Both scene and product images are encoded into a shared embedding space. Training uses **triplet loss** — pulling scene and matching product embeddings together, pushing mismatched ones apart.

At inference time, embeddings for all scenes and products are pre-computed and saved. Recommendations are then pure dot-product lookups against the product matrix.

---

## Usage

### 1. Train

```bash
python train_shop_the_look.py \
  --input_file pinterest/STL-Dataset/fashion.json \
  --image_dir artifacts/shop_the_look:v1 \
  --output_size 64 \
  --max_steps 30000
```

Run a hyperparameter sweep with W&B:

```bash
wandb sweep sweep.yaml
wandb agent <sweep-id>
```

### 2. Generate embeddings

```bash
python make_embeddings.py \
  --input_file pinterest/STL-Dataset/fashion.json \
  --image_dir artifacts/shop_the_look:v1 \
  --model_name pinterest_stl_model.pt \
  --out_dir embeddings
```

### 3. Generate recommendations

```bash
python model_recommendations.py \
  --scene_embed embeddings/scene_embed.json \
  --product_embed embeddings/product_embed.json \
  --top_k 5 \
  --output_dir recommendations
```

Each output file in `recommendations/` is an HTML page showing a scene and its top-K product matches.

### 4. Random baseline

```bash
python random_item_recommender.py \
  --input_file <catalog.json> \
  --output_html random_baseline.html
```

---