import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

merged_df = pd.read_csv("merged_user_accuracy_with_demographics.csv")  # 需先合併好 user_stats + demographic

# build the regression model
model = smf.ols("top1 ~ C(gender) + C(age_group) + C(skin_tone)", data=merged_df).fit()
print(model.summary())

with open("regression_summary.txt", "w") as f:
    f.write(model.summary().as_text())

# seaborn
sns.set(style="whitegrid", font_scale=1.2)

# Boxplot: Gender
plt.figure(figsize=(6, 4))
sns.boxplot(data=merged_df, x="gender", y="top1")
plt.title("Top-1 Accuracy by Gender")
plt.tight_layout()
plt.savefig("top1_by_gender.png")

# Boxplot: Age Group
plt.figure(figsize=(6, 4))
sns.boxplot(data=merged_df, x="age_group", y="top1")
plt.title("Top-1 Accuracy by Age Group")
plt.tight_layout()
plt.savefig("top1_by_age.png")

# Boxplot: Skin Tone
plt.figure(figsize=(6, 4))
sns.boxplot(data=merged_df, x="skin_tone", y="top1")
plt.title("Top-1 Accuracy by Skin Tone")
plt.tight_layout()
plt.savefig("top1_by_skin.png")
