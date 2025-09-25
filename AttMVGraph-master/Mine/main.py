# main_dataset1_pairs_stream.py
# -*- coding: utf-8 -*-
import argparse, json, os, random
import numpy as np
from scipy import io
from sklearn.model_selection import StratifiedKFold
import tensorflow as tf

from inits import load_data
from trainGcn import train_gcn
from trainNN import train_nn
from evaluation import evaluate_performance_two, get_max_avg_results

def _mean_var_std(values):
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr)); var = float(np.mean((arr - mean) ** 2)); std = float(np.sqrt(var))
    return mean, var, std

def compute_metric_stats_from_perflist(perf_list):
    scalar_keys = ["ppv","accuracy","precision","recall","AP","AUPR","auc","mcc","f1-score"]
    stats = {}
    for key in scalar_keys:
        vals = []
        for p in perf_list:
            if isinstance(p, dict) and key in p and np.isscalar(p[key]):
                vals.append(float(p[key]))
        if vals:
            mean, var, std = _mean_var_std(vals)
            stats[key] = {"values": vals, "mean": mean, "var": var, "std": std}
    return stats


def _detect_index_mode(labels):
    S, M = labels.shape
    yC = labels.reshape(-1, order="C").astype(int)
    yF = labels.reshape(-1, order="F").astype(int)
    rng = np.random.RandomState(0)
    n = min(8000, S*M)
    idxs = rng.choice(S*M, size=n, replace=False)
    okC = np.mean(yC[idxs] == labels[idxs // M, idxs % M])
    okF = np.mean(yF[idxs] == labels[idxs % S,  idxs // S])
    mode = "row" if okC >= okF else "col"
    print(f"[indexing-check] row_ok={okC:.4f}  col_ok={okF:.4f}  -> recommend {mode}", flush=True)
    return mode, yC.astype(np.int32)


def _quick_emb_sanity(labels, z_sm, z_mi, take=2000):
    S, M = labels.shape
    pos = np.argwhere(labels == 1)
    if pos.size > 0:
        take_pos = min(take, pos.shape[0])
        sel = np.random.choice(pos.shape[0], size=take_pos, replace=False)
        sm_idx = pos[sel, 0]; mi_idx = pos[sel, 1]
        dp_pos = np.sum(z_sm[sm_idx] * z_mi[mi_idx], axis=1)
        mean_pos = float(np.mean(dp_pos))
    else:
        mean_pos = float('nan')

    take_neg = min(take, S*M - int(labels.sum()))
    rng = np.random.RandomState(1)
    sm_rand = rng.randint(0, S, size=take_neg)
    mi_rand = rng.randint(0, M, size=take_neg)
    mask = (labels[sm_rand, mi_rand] == 0)
    sm_rand = sm_rand[mask]; mi_rand = mi_rand[mask]
    dp_neg = np.sum(z_sm[sm_rand] * z_mi[mi_rand], axis=1)
    mean_neg = float(np.mean(dp_neg))
    print(f"[emb-check] mean dot(pos)={mean_pos:.6f}  mean dot(neg)={mean_neg:.6f}  (pos should > neg)", flush=True)
# If you change to dataset 2, please modify accordingly
def main():
    print("TF version:", tf.__version__)
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--graphs', type=lambda s: [item for item in s.split(",")],
                        default=('dataset1_net1','dataset1_net2'))
    parser.add_argument('--attributes', type=lambda s: [item for item in s.split(",")],
                        default=('features','similarity'))
    parser.add_argument('--data_path', type=str, default='dataset1',help='dataset1,dataset2')

    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--epochs_net1', type=int, default=150)
    parser.add_argument('--epochs_net',  type=int, default=200)
    parser.add_argument('--hidden1', type=int, default=800)
    parser.add_argument('--hidden2', type=int, default=400)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--threshold', type=float, default=0.3)
    parser.add_argument('--k_folds', type=int, default=5)
    parser.add_argument('--model', type=str, default="gcn_vae")
    parser.add_argument('--seed', type=int, default=42, help='global random seed for full reproducibility')
    parser.add_argument('--n_repeats', type=int, default=10, help='Default 10 times')

    args = parser.parse_args()
    print(args)


    os.environ['PYTHONHASHSEED'] = str(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.set_random_seed(args.seed)

    # If you change to dataset 2, please modify accordingly
    version  = 'dataset1_net1+net2'
    save_dir = os.path.join("results", version)
    os.makedirs(save_dir, exist_ok=True)
    save_tag = "5k"
    mat_path = os.path.join(save_dir, f"{save_tag}_{version}.mat")

    if not os.path.exists(mat_path):
        print("Training (VGAE/GCN) to get node embeddings on dataset1 ...")
        embeddings_list = []
        for graph in args.graphs:
            print("#############################")
            print("Training", graph)
            tf.reset_default_graph()
            adj, features, labels, num_sm, num_mi, _ = load_data(graph, args)
            emb = train_gcn(features, adj, args, graph, num_sm, num_mi)
            embeddings_list.append(emb)
        embeddings = np.hstack(embeddings_list).astype(np.float32)
        io.savemat(mat_path, {'embeddings': embeddings, 'labels': labels})
        print(" embeddings->", mat_path)
    else:
        print(f"[mat] Loading {mat_path} ...", flush=True)
        mat = io.loadmat(mat_path)
        embeddings = mat['embeddings'].astype(np.float32, copy=False)
        labels     = mat['labels']
        num_sm, num_mi = labels.shape
        print("[mat] Loaded.", flush=True)


    S, M = labels.shape
    index_mode_reco, y_pairs = _detect_index_mode(labels)
    z_sm = embeddings[:S].astype(np.float32)
    z_mi = embeddings[S:].astype(np.float32)
    assert z_sm.shape[0] == S and z_mi.shape[0] == M, \
        f"Embedding split mismatch: z_sm={z_sm.shape}, z_mi={z_mi.shape}, S={S}, M={M}"
    print(f"[emb] z_sm={z_sm.shape}, z_mi={z_mi.shape}, d={z_sm.shape[1]}", flush=True)
    _quick_emb_sanity(labels, z_sm, z_mi, take=2000)

    all_indices = np.arange(S * M, dtype=np.int64)
    print("Total positives:", int(labels.sum()), " / total pairs:", labels.size, flush=True)


    n_repeats = int(args.n_repeats)
    all_perf_repeats = []

    for rep in range(1, n_repeats + 1):
        print(f"\n================ Repetition {rep}/{n_repeats} ================")

        kf = StratifiedKFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed + rep)

        perf_list = []
        for fold, (tr, te) in enumerate(kf.split(all_indices, y_pairs), 1):
            print(f"\n------ Fold {fold}/{args.k_folds} (rep {rep}) ------")
            print("Train pos/neg:",
                  int((y_pairs[tr] == 1).sum()),
                  int((y_pairs[tr] == 0).sum()))
            print(" Test  pos/neg:",
                  int((y_pairs[te] == 1).sum()),
                  int((y_pairs[te] == 0).sum()))


            y_prob, y_true_bal = train_nn(z_sm, z_mi, y_pairs, tr, te)

            y_pred = (y_prob.ravel() > args.threshold).astype(int)
            perf = evaluate_performance_two(
                y_true_bal.flatten(),
                y_pred,
                y_prob.ravel().tolist()
            )
            print(perf)
            perf_list.append(perf)

        all_perf_repeats.append(perf_list)

    # ========== Save three final result files ==========

    all_raw_out = os.path.join(save_dir, f"{save_tag}_{version}_all_raw_perfs.json")
    with open(all_raw_out, "w", encoding="utf-8") as f:
        json.dump({"all_repeats_folds": all_perf_repeats}, f, ensure_ascii=False, indent=2)
    print(f"[Saved all raw per-fold metrics across repeats] -> {all_raw_out}")


    flat_perf = [p for perf_list in all_perf_repeats for p in perf_list]
    final_metric_stats = compute_metric_stats_from_perflist(flat_perf)
    final_stats_out = os.path.join(save_dir, f"{save_tag}_{version}_final{n_repeats}x{args.k_folds}_stats.json")
    with open(final_stats_out, "w", encoding="utf-8") as f:
        json.dump({"metric_stats": final_metric_stats}, f, indent=2, ensure_ascii=False)
    print(f"[Final {n_repeats}×{args.k_folds} stats saved] -> {final_stats_out}")


    final_perf_result = get_max_avg_results(flat_perf)
    final_summary_out = os.path.join(save_dir, f"{save_tag}_{version}_final_summary.json")
    with open(final_summary_out, "w", encoding="utf-8") as f:
        json.dump(final_perf_result, f, ensure_ascii=False, indent=2)
    print(f"[Saved final summary over all folds] -> {final_summary_out}")

if __name__ == '__main__':
    main()
