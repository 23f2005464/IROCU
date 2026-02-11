import os
import numpy as np

EMBEDDING_DIR = "embeddings/seeds"

def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)


def save_seed_stats(mean_vec, var_vec, img_path):
    os.makedirs(EMBEDDING_DIR, exist_ok=True)
    name = os.path.splitext(os.path.basename(img_path))[0]

    np.savez(
        os.path.join(EMBEDDING_DIR, f"{name}.npz"),
        mean=mean_vec,
        var=var_vec
    )


def load_seed_stats():
    stats = {}
    for f in os.listdir(EMBEDDING_DIR):
        if f.endswith(".npz"):
            data = np.load(os.path.join(EMBEDDING_DIR, f))
            mean = data["mean"]
            mean = mean / (np.linalg.norm(mean) + 1e-8)  # ✅ normalize again (safety)
            stats[f.replace(".npz", "")] = (mean, data["var"])
    return stats


def match(test_mean, test_var, seed_stats):
    scores = {}
    for name, (m, v) in seed_stats.items():
        sim = cosine(test_mean, m)
        var_diff = np.mean(np.abs(test_var - v))
        scores[name] = (sim, var_diff)
        print(name, "sim:", round(sim, 3), "var_diff:", round(var_diff, 4))
    return scores


def auto_learn_thresholds(seed_stats, k=2.0):
    names = list(seed_stats.keys())
    sims, vars_ = [], []

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m1, v1 = seed_stats[names[i]]
            m2, v2 = seed_stats[names[j]]
            sims.append(cosine(m1, m2))
            vars_.append(np.mean(np.abs(v1 - v2)))

    mu_sim, std_sim = np.mean(sims), np.std(sims)
    mu_var, std_var = np.mean(vars_), np.std(vars_)

    sim_th = mu_sim - k * std_sim
    var_th = mu_var + k * std_var

    print("\n[Auto Thresholds Learned]")
    print(f"SIM_THRESHOLD = {sim_th:.3f}")
    print(f"VAR_THRESHOLD = {var_th:.4f}")

    return sim_th, var_th


# -------------------------------------------------
# Decision logic
# -------------------------------------------------
def decide(scores, sim_th, var_th):
    best = max(scores, key=lambda k: scores[k][0])
    sim, var = scores[best]

    if sim >= sim_th and var <= var_th:
        return "ACCEPT", best, sim, var
    return "REJECT", None, sim, var
