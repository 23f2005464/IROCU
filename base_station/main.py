import shutil
import os
from validation.embeddings import load_embedding_model, image_to_stats
from validation.similarity import (
    save_seed_stats,
    load_seed_stats,
    match,
    decide,
    auto_learn_thresholds
)

# ----------------------------------
# CONFIG
# ----------------------------------
seed_image_paths = [
    f"images/seed_images/seed_{i}.jpg" for i in range(1, 6)
]

while True:
    image_dir = "images/received_images"
    name=input("Enter the name of the received image (with extension, e.g., can.png): ")
    
    TEST_IMAGE_PATH = os.path.join(image_dir, name)
    
    model = load_embedding_model()
    
    # ----------------------------------
    # SEEDING PHASE
    # ----------------------------------
    for path in seed_image_paths:
        if path and os.path.exists(path):
            continue  # Skip if embedding already exists
        else :
            mean_vec, var_vec = image_to_stats(path, model)
            save_seed_stats(mean_vec, var_vec, path)
    
    seed_stats = load_seed_stats()
    
    # ----------------------------------
    # SELF-SIMILARITY SANITY CHECK
    # ----------------------------------
    m, v = seed_stats["seed_4"]
    print("\nSELF CHECK")
    print("SELF SIM:", round((m @ m), 4))
    print("SELF VAR:", round((v - v).mean(), 6))
    
    # ----------------------------------
    # AUTO THRESHOLDS
    # ----------------------------------
    SIM_TH, VAR_TH = auto_learn_thresholds(seed_stats, k=2.0)
    
    # ----------------------------------
    # VALIDATION PHASE
    # ----------------------------------
    test_mean, test_var = image_to_stats(TEST_IMAGE_PATH, model)
    scores = match(test_mean, test_var, seed_stats)
    decision, match_name, sim, var = decide(scores, SIM_TH, VAR_TH)
    
    print("\nDecision:", decision)
    print("Match:", match_name)
    print("Similarity:", round(sim, 3))
    print("Variance diff:", round(var, 6))
