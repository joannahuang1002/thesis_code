from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import pandas as pd

y_true = df["top1_correct"].fillna(0).astype(int)
y_score = df["logit_margin"]

fpr, tpr, _ = roc_curve(y_true, y_score)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, color="darkorange", lw=2,
         label=f"ROC curve (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("I3D – ROC Curve (per-video Top-1 correctness)")
plt.legend(loc="lower right")
plt.show()

print("AUC =", roc_auc)

