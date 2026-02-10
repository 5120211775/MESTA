import json
import os
import torch
import numpy as np
from tqdm import tqdm

# --- Critical Modification: Set Hugging Face Mirror Source ---
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# Try importing, prompt for installation if not found
try:
    from sentence_transformers import SentenceTransformer, util
except ImportError:
    print("Installing necessary libraries...")
    os.system("pip install sentence-transformers tqdm")
    from sentence_transformers import SentenceTransformer, util

# 1. Environment Configuration and Model Loading
device = "cuda" if torch.cuda.is_available() else "cpu"
# Using this model is very fast on high-end GPUs like the 4090
model_name = 'all-MiniLM-L6-v2'

print(f"Loading model {model_name} from mirror site...")
try:
    # If the mirror site is still slow, replace with a local path or alternative model name
    model = SentenceTransformer(model_name, device=device)
except Exception as e:
    print(f"Model loading failed: {e}")
    print(
        "Tip: Please check your connection. If 'ping hf-mirror.com' fails, contact your admin or download the model manually.")
    exit()


def normalize_text(text):
    if not isinstance(text, str):
        text = str(text)
    return text.strip().lower()


def calculate_lcs_dp(sim_matrix, threshold=0.9):
    n, m = sim_matrix.shape
    match_matrix = (sim_matrix >= threshold).cpu().numpy()

    dp = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if match_matrix[i - 1, j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[n, m]


def process_and_evaluate(file_path):
    print(f"\n>>> Reading file: {os.path.basename(file_path)}")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # --- Phase 1: Text Deduplication and Batch Encoding ---
    unique_texts = set()
    for item in data:
        unique_texts.add(normalize_text(item.get("pre_generated_answer", "")))
        unique_texts.add(normalize_text(item.get("ground_truth_answer", "")))
        for s in item.get("ground_truth_steps", []):
            unique_texts.add(normalize_text(s.get('text', '')))
        for s in item.get("pre_generated_steps", []):
            unique_texts.add(normalize_text(s))

    unique_texts = list(unique_texts)
    print(f"Total unique texts: {len(unique_texts)} lines. Performing GPU Batch Encoding...")

    # 4090 with 24G VRAM can easily handle batch_size=256
    embeddings = model.encode(unique_texts, batch_size=256, convert_to_tensor=True, show_progress_bar=True)
    emb_dict = dict(zip(unique_texts, embeddings))

    # --- Phase 2: Metric Calculation ---
    res_scores = []
    step_scores = []

    print(f"Calculating evaluation metrics for {len(data)} items...")
    for item in tqdm(data, desc="Calculating"):
        # Outcome Score (S_res)
        p_ans = normalize_text(item.get("pre_generated_answer", ""))
        s_ans = normalize_text(item.get("ground_truth_answer", ""))

        if p_ans == s_ans:
            s_res = 1.0
        else:
            sim_ans = util.cos_sim(emb_dict[p_ans], emb_dict[s_ans]).item()
            s_res = 1.0 if sim_ans >= 0.9 else 0.0
        res_scores.append(s_res)

        # Process Score (S_step)
        c_std_texts = [normalize_text(s.get('text', '')) for s in item.get("ground_truth_steps", [])]
        c_pred_texts = [normalize_text(s) for s in item.get("pre_generated_steps", [])]

        if not c_std_texts or not c_pred_texts:
            s_step = 0.0
        else:
            std_embs = torch.stack([emb_dict[t] for t in c_std_texts])
            pred_embs = torch.stack([emb_dict[t] for t in c_pred_texts])
            sim_matrix = util.cos_sim(std_embs, pred_embs)

            lcs_val = calculate_lcs_dp(sim_matrix, threshold=0.5)
            s_step = lcs_val / len(c_std_texts)

        step_scores.append(s_step)

    avg_res = np.mean(res_scores) if res_scores else 0
    avg_step = np.mean(step_scores) if step_scores else 0

    return avg_res, avg_step


def main():
    source_dir = 'dataset3'
    target_files = ['abnormal_dataset.json', 'solution_dataset.json']
    log_file = "evaluation_report.txt"

    final_results = {}

    with open(log_file, "w", encoding="utf-8") as log:
        log.write("=== Experimental Evaluation Report ===\n")

        for file_name in target_files:
            path = os.path.join(source_dir, file_name)
            if not os.path.exists(path):
                continue

            avg_res, avg_step = process_and_evaluate(path)
            final_results[file_name] = (avg_res, avg_step)

            log.write(f"\nDataset: {file_name}\n")
            log.write(f"  - Avg S_res (Result Accuracy): {avg_res:.4f}\n")
            log.write(f"  - Avg S_step (Process Score): {avg_step:.4f}\n")

    print("\n" + "=" * 45)
    print("Evaluation Task Completed!")
    print("-" * 45)
    for file, (res, step) in final_results.items():
        print(f"【{file}】")
        print(f"  Result Score (S_res): {res:.4f}")
        print(f"  Process Score (S_step): {step:.4f}")
    print("-" * 45)
    print(f"Detailed report saved to: {log_file}")
    print("=" * 45)


if __name__ == "__main__":
    main()