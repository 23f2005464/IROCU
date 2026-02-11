import cv2
import numpy as np
import tensorflow as tf
import os


EMBEDDING_DIR = "embeddings/seeds"
def load_embedding_model():
    model = tf.keras.applications.ResNet50(
        include_top=False,
        weights="imagenet",
        pooling="avg",
        input_shape=(224, 224, 3)
    )
    model.trainable = False
    return model


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise RuntimeError(f"Image not found: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def extract_patches(img, grid=4):
    h, w, _ = img.shape
    ph, pw = h // grid, w // grid
    patches = []

    for i in range(grid):
        for j in range(grid):
            patch = img[i*ph:(i+1)*ph, j*pw:(j+1)*pw]
            patch = cv2.resize(patch, (224, 224))
            patches.append(patch)

    return np.array(patches)


# -------------------------------------------------
# ImageNet normalization
# -------------------------------------------------
def preprocess_patches(patches):
    patches = patches.astype(np.float32)
    patches = tf.keras.applications.resnet.preprocess_input(patches)
    return patches


# -------------------------------------------------
# Extract statistical embedding (FIXED)
# -------------------------------------------------
def image_to_stats(img_path, model, grid=4):
    image_name = os.path.splitext(os.path.basename(img_path))[0]
    emb_path = os.path.join(EMBEDDING_DIR, f"{image_name}.npz")

    # ----------------------------------
    # IF EMBEDDING EXISTS → LOAD
    # ----------------------------------
    if os.path.exists(emb_path):
        print(f"[LOAD] Embedding exists for {image_name}")
        data = np.load(emb_path)
        return data["mean"], data["var"]

    # ----------------------------------
    # ELSE → COMPUTE & SAVE
    # ----------------------------------
    print(f"[CREATE] Computing embedding for {image_name}")
   
    img = load_image(img_path)
    patches = extract_patches(img, grid)
    patches = preprocess_patches(patches)

    feats = model.predict(patches, verbose=0)  # (N, 2048)

    mean_feat = np.mean(feats, axis=0)
    mean_feat = mean_feat / (np.linalg.norm(mean_feat) + 1e-8)  # ✅ L2 normalize

    var_feat = np.var(feats, axis=0)

    return mean_feat, var_feat
