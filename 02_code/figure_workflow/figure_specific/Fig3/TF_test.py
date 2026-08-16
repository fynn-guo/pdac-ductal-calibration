import pandas as pd
# 加载矩阵的 header
df_cols = pd.read_csv("scenic_counts.csv", nrows=0).columns[1:] # 略过第一列 index
# 加载 TF 列表
tfs = pd.read_csv("hs_tfs.txt", header=None)[0].tolist()

# 检查交集
intersect = set(df_cols).intersection(set(tfs))
print(f"矩阵基因数: {len(df_cols)}")
print(f"TF 列表数: {len(tfs)}")
print(f"匹配成功的 TF 数: {len(intersect)}")
