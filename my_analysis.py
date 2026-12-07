import pandas as pd

monthly = pd.read_csv("monthly.csv", parse_dates=["Month"])
q1 = pd.read_csv("questions_1.csv", parse_dates=["CreationDate"])
q2 = pd.read_csv("questions_2.csv", parse_dates=["CreationDate"])
patch = pd.read_csv("patch.csv", parse_dates=["CreationDate"])

# questions_1 ناقص: نشيل مارس ويونيو 2021 ونحط بدالهم patch
bad = q1["CreationDate"].dt.strftime("%Y-%m").isin(["2021-03", "2021-06"])
q = pd.concat([q1[~bad], patch, q2])

print(q.shape)
print(q.isna().sum())
print(q["Id"].duplicated().sum())
# ---------- Step 2: Cleaning ----------
q = q.drop_duplicates("Id").dropna(subset=["Title", "Tags"])

chatgpt = pd.Timestamp("2022-11-30")
q["Period"] = "Before"
q.loc[q["CreationDate"] >= chatgpt, "Period"] = "After"

q["TitleLength"] = q["Title"].str.len()
q["TagCount"] = q["Tags"].str.count("<")
q["Answered"] = (q["AnswerCount"] > 0).astype(int)
q["Accepted"] = q["AcceptedAnswerId"].notna().astype(int)

print(q["Period"].value_counts())
print(q[["Title", "TitleLength", "TagCount", "Answered", "Accepted"]].head())
# ---------- Step 3: Monthly volume ----------
import matplotlib.pyplot as plt

total = monthly[monthly["Tag"] == "ALL"].sort_values("Month")

plt.figure(figsize=(10, 5))
plt.plot(total["Month"], total["Questions"])
plt.axvline(chatgpt, color="red", linestyle="--", label="ChatGPT release")
plt.title("Stack Overflow questions per month")
plt.xlabel("Month")
plt.ylabel("Questions")
plt.legend()
plt.tight_layout()
plt.savefig("1_volume.png", dpi=150)
plt.show()
# ---------- Step 4: Languages ----------
pivot = monthly.pivot(index="Month", columns="Tag", values="Questions")

before = pivot.loc["2021-12-01":"2022-11-01"].mean()
after = pivot.loc["2025-11-01":"2026-10-01"].mean()

change = ((after - before) / before * 100).drop("ALL").sort_values()
print(change.round(1))

plt.figure(figsize=(8, 5))
change.plot.barh()
plt.title("Change in monthly questions (%)")
plt.tight_layout()
plt.savefig("2_languages.png", dpi=150)
plt.show()
# ---------- Step 5: Before vs after ----------
cols = ["BodyLength", "TitleLength", "TagCount", "Score", "Answered", "Accepted"]
summary = q.groupby("Period")[cols].mean()
print(summary.round(2).T)
summary.round(2).to_csv("before_after.csv")

answer_rate = q.groupby(q["CreationDate"].dt.to_period("M"))["Answered"].mean()

plt.figure(figsize=(10, 5))
answer_rate.plot()
plt.title("Share of questions with at least one answer")
plt.tight_layout()
plt.savefig("3_answer_rate.png", dpi=150)
plt.show()
# ---------- Step 6: Model ----------
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report

q["Hour"] = q["CreationDate"].dt.hour
q["Weekday"] = q["CreationDate"].dt.dayofweek
q["Year"] = q["CreationDate"].dt.year

features = ["BodyLength", "TitleLength", "TagCount", "Hour", "Weekday", "Year"]
X_train, X_test, y_train, y_test = train_test_split(
    q[features], q["Answered"], test_size=0.2, random_state=42, stratify=q["Answered"])

model = RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                               class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

print("ROC AUC:", round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 3))
print(classification_report(y_test, model.predict(X_test)))
# ---------- Step 7: Feature importance ----------
importance = pd.Series(model.feature_importances_, index=features).sort_values()

plt.figure(figsize=(8, 5))
importance.plot.barh()
plt.title("Feature importance")
plt.tight_layout()
plt.savefig("4_importance.png", dpi=150)
plt.show()