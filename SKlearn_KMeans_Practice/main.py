import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.ensemble import RandomForestClassifier

# 数据生成，生成为三列，200行的数据，三列为annual_spend, Visits_per_mo, 和 device，device的内容为String，
# 后续需转换成数字代表不同classification的String，因为SKlearn不计算使用非数字内容

rng = np.random.default_rng(0)
n = 600
df = pd.DataFrame({
    "annual_spend":  np.r_[rng.normal(200, 50, 200), rng.normal(1500, 300, 200), rng.normal(600, 100, 200)],
    "visits_per_mo": np.r_[rng.normal(2, 1, 200),   rng.normal(12, 3, 200),     rng.normal(6, 2, 200)],
    "device":        rng.choice(["mobile", "desktop", "tablet"], n),
})
df.loc[rng.choice(n, 30, replace=False), "annual_spend"] = np.nan   # 故意留 30 个缺失值
new_customer = pd.DataFrame({"annual_spend": [900], "visits_per_mo": [8], "device": ["mobile"]})

# 数据处理，把空的数据换成median，把所有数据独立列的内部分部全部standardize方便后续K-mean的处理
# 所有classification 的 String数据全部被替换成数字，使用 OneHotEncoder
# 这里使用一个小的 pipeline,被用在ColumnTransformer里面call，
# 就和python，java的不同class之间关系一样，这里的SKlearn内部也使用了同样的 object——oriented programing

num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

#处理后得到的列名可以和原列名同样
transform = ColumnTransformer([
    ("annual_spend", num_pipe,["annual_spend"]),
    ("visits_per_mo", num_pipe, ["visits_per_mo"]),
    ("device", OneHotEncoder(),["device"])
])

# n_cluster 就是有几个不同的 classifications
# random_state 是初始的随机选点的 random seed
model = Pipeline([
    ("transform", transform),
    ("model", KMeans(n_clusters=3, random_state=0)),
])

# 新建一列，model 会 return 一个np array，里面是按顺序排好的分类 clusters
model.fit(df)
df["cluster"] = model.predict(df)
print(df.groupby("cluster")[["annual_spend", "visits_per_mo"]].mean())

# fit 是在SKlearn中常用常见的一个method，不同的 processor 都有自己的fit，而且效果不一样。
# K-Mean，Regression 的不一样，transform，SimpleImputer，StandardScaler 都有自己的但也不一样，
# 但是所有 fit 都有个共同点就是可以被概括成“学习”的行为，这个学习行为是和“取结果”行为去分开的
# 我们使用一个processor之前永远要先 fit 一下，再“取结果”，不同processor的“取结果”method 不一样，
# 比如 K-mean的叫 predict(), transform的就叫transform(),
# 我下面是把transform的object名字也取成了transform了，所以会看到transform.transform()

# 这里我们通过drop去除掉所有的 predict 结果，用这组没答案的原数据和下面的for loop 测测不同的 cluster 数结果如何

X = df.drop(columns = "cluster")
transform.fit(X)
#我们后面要用到silhouette test来检测效果，这个test必须用被standardize的原数据
X_Silhouette = transform.transform(X)

for k in range(2,7):
    pipe = Pipeline([
        ("transform", transform),
        ("model", KMeans(n_clusters=k, random_state=0)),
    ])
    pipe.fit(X)
    # lbael 是 predict 的结果
    label = pipe.predict(X)
    # silhouette test 可以检测cluster带来的结果分布是否清晰，检测结果越靠近 1 越清晰
    print(k, "silhouette:", silhouette_score(X_Silhouette, label))

# 现在我们来给 new_customer 做分配，这一步会体现 predict 在K-mean的本质
# 实际上 fit这一步才是K-mean找cluster中心的过程
# predict只是给被传进去的分配一个适配的cluster中心，是在做classification，就像KNN一样
# new customer 只有一个，这里会print出 2，就是说我们的新customer被分到了2

print(model.predict(new_customer))

# 这是一个使用 Random Forest processor的例子，尽量保持简短了，主要的关注点就是 fit 的时候要同时带上 y，
# y 是一个独立的label list， processor 会自动把括号内第二位的 lsit 当作是 label，用来做 supervised training
# 最后 new 这一组数据会被 fit 好的 pipeline and random forest model predict，然后输出结果
X = pd.DataFrame({
    "annual_spend":  [200, 1500, 600, 250, 1400, 650],
    "visits_per_mo": [2, 12, 6, 3, 11, 7],
    "device":        ["mobile", "desktop", "tablet", "tablet", "mobile", "desktop"],
})
y = ["low", "high", "mid", "low", "high", "mid"]

transform = ColumnTransformer([
    ("num", StandardScaler(), ["annual_spend", "visits_per_mo"]),
    ("cat", OneHotEncoder(),  ["device"]),
])
model = Pipeline([
    ("transform", transform),
    ("model", RandomForestClassifier(random_state=0)),
])

model.fit(X, y)

new = pd.DataFrame({
    "annual_spend":  [900, 180, 1600],
    "visits_per_mo": [8, 1, 13],
    "device":        ["mobile", "tablet", "desktop"],
})
print(model.predict(new))