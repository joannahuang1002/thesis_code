#!/usr/bin/env python3
import os
import math
import argparse
import csv

import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import numpy as np

from torchvision import transforms
import videotransforms
from pytorch_i3d import InceptionI3d
from aslcitizen_dataset import ASLCitizen as Dataset
from tqdm import tqdm
from operator import add

torch.manual_seed(0)
np.random.seed(0)
cudnn.benchmark = False
cudnn.enabled = True
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def eval_metrics(sortedArgs, label):
    res, = np.where(sortedArgs == label)
    dcg = 1 / math.log2(res[0] + 1 + 1)
    mrr = 1 / (res[0] + 1)
    if res < 1:
        return res[0], [dcg, 1, 1, 1, 1, mrr]
    elif res < 5:
        return res[0], [dcg, 0, 1, 1, 1, mrr]
    elif res < 10:
        return res[0], [dcg, 0, 0, 1, 1, mrr]
    elif res < 20:
        return res[0], [dcg, 0, 0, 0, 1, mrr]
    else:
        return res[0], [dcg, 0, 0, 0, 0, mrr]

def _pick_from_name(name_dict, keys):
    for k in keys:
        if k in name_dict:
            return name_dict[k]
    # fallback: if any entry in dict looks like a filepath, use that (basename)
    for v in name_dict.values():
        if isinstance(v, (list, tuple)) and v and isinstance(v[0], str) and ("/" in v[0] or "\\" in v[0]):
            return [os.path.basename(x) for x in v]
        if isinstance(v, str) and ("/" in v or "\\" in v):
            return [os.path.basename(v)]
    return None

def main():
    parser = argparse.ArgumentParser(description="ASL Citizen I3D testing with robust per-video CSV outputs")
    parser.add_argument("--datadir", type=str, default="/home/paperspace/videos/", help="Base directory of videos")
    parser.add_argument("--train_csv", type=str, default="/home/paperspace/train.csv", help="Train CSV (for gloss_dict)")
    parser.add_argument("--csv_path", type=str, default="/home/paperspace/test_subset_for_inference.csv", help="Test CSV (subset recommended)")
    parser.add_argument("--weights", type=str, default="/home/paperspace/ASL_citizen_I3D_weights.pt", help="Path to model weights")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--num_classes", type=int, default=2731, help="Number of classes")
    parser.add_argument("--save_csv", type=str, default="/home/paperspace/accuracy_per_video.csv", help="Where to save per-video minimal CSV")
    parser.add_argument("--save_top5_csv", type=str, default="/home/paperspace/video_predictions_behavior.csv", help="Where to save per-video top5 CSV")
    args = parser.parse_args()

    train_transforms = transforms.Compose([videotransforms.RandomCrop(224),
                                           videotransforms.RandomHorizontalFlip()])
    test_transforms = transforms.Compose([videotransforms.CenterCrop(224)])

    train_ds = Dataset(datadir=args.datadir, transforms=train_transforms, video_file=args.train_csv)
    test_ds = Dataset(datadir=args.datadir, transforms=test_transforms, video_file=args.csv_path, gloss_dict=train_ds.gloss_dict)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    gloss2idx = train_ds.gloss_dict
    idx2gloss = {v: k for k, v in gloss2idx.items()}

    i3d = InceptionI3d(400, in_channels=3)
    i3d.replace_logits(args.num_classes)
    state = torch.load(args.weights, map_location="cpu")
    i3d.load_state_dict(state)
    i3d.cuda().eval()

    count_total = 0
    count_correct = [0, 0, 0, 0, 0, 0]
    conf_matrix = np.zeros((len(gloss2idx), len(gloss2idx)))
    gloss_count = np.zeros(len(gloss2idx))
    user_stats = {}
    user_counts = {}

    rows_minimal = []
    rows_top5 = []

    printed_keys = False

    for batch in tqdm(test_loader, desc="Testing videos", unit="video"):
        try:
            inputs, name, labels = batch
            inputs = inputs.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)

            # Try to get users and filenames with multiple possible keys
            users = _pick_from_name(name, ["user","participant","participant_id","signer","signer_id","uid","user_id"])
            filenames = _pick_from_name(name, ["video","video_filename","filename","file","path","video_path","videopath","vid","name"])

            if users is None or filenames is None:
                if not printed_keys:
                    print("[DEBUG] name dict keys:", list(name.keys()))
                    printed_keys = True
                # try last-resort defaults
                if users is None:
                    users = ["unknown"] * inputs.size(0)
                if filenames is None:
                    filenames = [f"sample_{count_total+i}.mp4" for i in range(inputs.size(0))]

            t = inputs.size(2)
            with torch.no_grad():
                per_frame_logits = i3d(inputs)
                per_frame_logits = F.interpolate(per_frame_logits, size=t, mode='linear', align_corners=False)
                predictions = torch.max(per_frame_logits, dim=2)[0]
                probs = F.softmax(predictions, dim=1)

            conf, pred = torch.max(probs, dim=1)
            true_args = torch.argmax(torch.max(labels, dim=2)[0], dim=1)
            pred_args = torch.argsort(probs, dim=1, descending=True)

            B = pred.shape[0]
            for i in range(B):
                gti = int(true_args[i].item())
                top1 = int(pred[i].item())
                top1_conf = float(conf[i].item())
                u = users[i] if isinstance(users, (list,tuple)) else users
                fn = filenames[i] if isinstance(filenames, (list,tuple)) else filenames

                res_idx, counts = eval_metrics(pred_args[i].cpu().numpy(), gti)
                count_correct[:] = list(map(add, counts, count_correct))
                count_total += 1
                conf_matrix[gti, top1] += 1
                gloss_count[gti] += 1

                if u not in user_counts:
                    user_counts[u] = 1
                    user_stats[u] = counts
                else:
                    user_counts[u] += 1
                    user_stats[u] = list(map(add, counts, user_stats[u]))

                rows_minimal.append({
                    "video_filename": os.path.basename(fn),
                    "top1_correct": int(top1 == gti),
                    "top1_pred": top1,
                    "top1_confidence": top1_conf
                })

                top5 = pred_args[i][:5].tolist()
                rows_top5.append([
                    os.path.basename(fn),
                    idx2gloss[gti],
                    idx2gloss[top5[0]] if len(top5) > 0 else "",
                    idx2gloss[top5[1]] if len(top5) > 1 else "",
                    idx2gloss[top5[2]] if len(top5) > 2 else "",
                    idx2gloss[top5[3]] if len(top5) > 3 else "",
                    idx2gloss[top5[4]] if len(top5) > 4 else "",
                    int(top1 == gti),
                    u
                ])

        except Exception as e:
            print(f"[WARN] Batch failed with error: {e}")
            if not printed_keys and isinstance(batch, (list, tuple)) and len(batch) >= 2:
                try:
                    _, name_debug, _ = batch
                    print("[DEBUG] name dict keys (on error):", list(name_debug.keys()))
                except Exception:
                    pass
            continue

    if args.save_csv:
        with open(args.save_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["video_filename","top1_correct","top1_pred","top1_confidence"])
            writer.writeheader()
            writer.writerows(rows_minimal)
        print(f"[INFO] Wrote per-video minimal results to {args.save_csv}")

    if args.save_top5_csv:
        with open(args.save_top5_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["video_filename","true_label","top1","top2","top3","top4","top5","top1_correct","user"])
            writer.writerows(rows_top5)
        print(f"[INFO] Wrote per-video top5 results to {args.save_top5_csv}")

if __name__ == "__main__":
    main()
