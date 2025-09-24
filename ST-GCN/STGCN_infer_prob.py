#!/usr/bin/env python3
import os, json
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader

DATADIR        = "/home/paperspace/poses75_fast/"          
TRAIN_CSV      = "/home/paperspace/train.csv"
TEST_CSV       = "/home/paperspace/test.csv"
POSE_MAP_TRAIN = "/home/paperspace/pose_mapping_train.csv"
POSE_MAP_TEST  = "/home/paperspace/pose_mapping_test.csv"
WEIGHTS = "/home/paperspace/finetune_out_hard/stgcn_finetuned_last.pth"

OUT_DIR        = "/home/paperspace/infer2_out"
PRED_CSV       = os.path.join(OUT_DIR, "predictions.csv")
ANALYSIS_CSV   = os.path.join(OUT_DIR, "analysis_ready.csv")
SUMMARY_SIGNER = os.path.join(OUT_DIR, "summary_by_signer.csv")
SUMMARY_GROUPS = os.path.join(OUT_DIR, "summary_by_groups.csv")

os.makedirs(OUT_DIR, exist_ok=True)

#Run faster
torch.set_default_dtype(torch.float32)
torch.manual_seed(0); np.random.seed(0)
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = True
device = "cuda:0" if torch.cuda.is_available() else "cpu"

from architecture.st_gcn import STGCN
from architecture.fc import FC
from architecture.network import Network
from asl_citizen_dataset_pose import ASLCitizen as Dataset

def first_of(cols, df):
    for c in cols:
        if c in df.columns: return c
    return None

def main():
    # 1) Use train.csv make gloss_dict
    train_ds_tmp = Dataset(datadir=DATADIR, video_file=TRAIN_CSV, pose_map_file=POSE_MAP_TRAIN)
    gloss2idx = train_ds_tmp.gloss_dict
    idx2gloss = {v: k for k, v in gloss2idx.items()}
    n_classes = len(gloss2idx)
    print(f"[info] gloss_dict complete，class={n_classes}")

    # 2) Test dataset（with same gloss_dict）
    test_ds = Dataset(datadir=DATADIR, video_file=TEST_CSV, gloss_dict=gloss2idx, pose_map_file=POSE_MAP_TEST)
    if len(test_ds) == 0:
        raise RuntimeError("Nothing in test_ds . Check TEST_CSV / pose_mapping_test.csv their videos。")

    # Make the inference run faster
    test_loader = DataLoader(
        test_ds,
        batch_size=128,           
        shuffle=False,
        num_workers=8,           
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
        drop_last=False
    )

    # Build the model and insert weight（turn into float32）
    graph_args = {'num_nodes': 27, 'center': 0,
                  'inward_edges': [[2, 0], [1, 0], [0, 3], [0, 4], [3, 5],
                                   [4, 6], [5, 7], [6, 17], [7, 8], [7, 9],
                                   [9, 10], [7, 11], [11, 12], [7, 13], [13, 14],
                                   [7, 15], [15, 16], [17, 18], [17, 19], [19, 20],
                                   [17, 21], [21, 22], [17, 23], [23, 24], [17, 25], [25, 26]]}
    stgcn = STGCN(in_channels=2, graph_args=graph_args, edge_importance_weighting=True)
    fc = FC(n_features=256, num_class=n_classes, dropout_ratio=0.05)
    model = Network(encoder=stgcn, decoder=fc).to(device)

    print(f"[info] loading weights: {WEIGHTS}")
    state = torch.load(WEIGHTS, map_location=device)
    model.load_state_dict(state)
    model.float()
    model.eval()

    # inference with softmax MSP / margin / logit_margin
    rows = []
    with torch.inference_mode():
        for batch in tqdm(test_loader, desc="Infer", mininterval=1.0):
            inputs, name, labels = batch   # inputs: (N,C,T,V,1), labels: one-hot
            inputs = inputs.to(device, dtype=torch.float32, non_blocking=True)

            logits = model(inputs)                                  # (N, C)
            probs  = torch.softmax(logits, dim=1)                   # (N, C)

            # top1/top2 probability and index（for MSP / margin）
            top2_prob, top2_idx = torch.topk(probs, k=2, dim=1)     # (N, 2)
            top1_prob = top2_prob[:, 0].detach().cpu().numpy().reshape(-1)
            top2_prob_only = top2_prob[:, 1].detach().cpu().numpy().reshape(-1)
            top1_idx = top2_idx[:, 0].detach().cpu().numpy().reshape(-1)

            # logit margin
            logit_top2 = torch.topk(logits, k=2, dim=1).values
            top1_logit = logit_top2[:, 0].detach().cpu().numpy().reshape(-1)
            top2_logit = logit_top2[:, 1].detach().cpu().numpy().reshape(-1)
            logit_margin = top1_logit - top2_logit
            margin = top1_prob - top2_prob_only

        
            top5_idx = torch.topk(probs, k=5, dim=1).indices.detach().cpu().numpy()

            # true labels (Extract argmax from one-hot)
            true_idx = torch.argmax(labels, dim=1).cpu().numpy().reshape(-1)

     
            if isinstance(name, dict):
                vids = name.get("filename") or name.get("video_filename") or name.get("video") or [""]*len(top1_idx)
            else:
                vids = [""]*len(top1_idx)

            N = len(top1_idx)
            for i in range(N):
                ti = int(true_idx[i]); pi = int(top1_idx[i])
                true_gloss = idx2gloss[ti]
                pred_gloss = idx2gloss[pi]
                t5_idx = list(map(int, top5_idx[i].reshape(-1).tolist()))
                t5_gloss = ";".join(idx2gloss[j] for j in t5_idx)

                rows.append({
                    "video_filename": str(vids[i]),
                    "true_idx": ti,
                    "true_label": true_gloss,
                    "pred_idx": pi,
                    "pred_label": pred_gloss,
                    "top1_correct": int(pi == ti),
                    "top1_prob": float(top1_prob[i]),           # MSP 
                    "margin": float(margin[i]),                 # prob diff 
                    "logit_margin": float(logit_margin[i]),     # logit diff (For ROC/AUC)
                    "top5_labels": t5_gloss,
                    "top5_correct": int(ti in t5_idx)
                })

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(PRED_CSV, index=False)
    print(f"[done] wrote predictions → {PRED_CSV}  (rows={len(pred_df)})")

    # Integrate into analysis_ready.csv
    test_df = pd.read_csv(TEST_CSV)
    cand = ["Video file","video_file","video_filename","filename","Video","video","video name","video_name"]
    vcol = None
    norm = [x.replace(" ", "").lower() for x in cand]
    for c in test_df.columns:
        k = c.replace(" ", "").lower()
        if k in norm or ("video" in k and ("file" in k or "name" in k)):
            vcol = c; break
    if vcol is None:
        raise KeyError(f"Cannot find the videos in test.csv：{list(test_df.columns)}")

    test_df = test_df.rename(columns={vcol: "video_filename"})
    for df in (test_df, pred_df):
        df["video_filename"] = df["video_filename"].astype(str).str.strip()

    merged = test_df.merge(pred_df, on="video_filename", how="left")
    merged.to_csv(ANALYSIS_CSV, index=False)
    print(f"[done] wrote analysis table → {ANALYSIS_CSV}  (rows={len(merged)})")

    # summary
    signer_col = first_of(["signer","signer_id","participant","participant_id","pid","Participant ID"], merged)
    if signer_col is not None and "top1_correct" in merged.columns:
        s = merged.groupby(signer_col)["top1_correct"].agg(["mean","count"]).rename(columns={"mean":"top1_acc","count":"n"})
        s.to_csv(SUMMARY_SIGNER)
        print(f"[done] summary_by_signer → {SUMMARY_SIGNER}")

    group_cands = [c for c in ["gender","age_group","skin_tone","brightness_class","resolution_class",
                               "Gender","Age Group","Skin Tone"] if c in merged.columns]
    if group_cands and "top1_correct" in merged.columns:
        g = merged.groupby(group_cands)["top1_correct"].agg(["mean","count"]).reset_index().rename(columns={"mean":"top1_acc","count":"n"})
        g.to_csv(SUMMARY_GROUPS, index=False)
        print(f"[done] summary_by_groups → {SUMMARY_GROUPS}")

    print("\nALL DONE ")

if __name__ == "__main__":
    main()
