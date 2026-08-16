import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

expr = pd.read_csv(snakemake.input.expr, index_col=0)
meta = pd.read_csv(snakemake.input.meta, index_col=0)

# 对比 Tumor vs Normal (简单 T-test 示例)
t_samples = meta[meta['group'] == 'Tumor'].index
n_samples = meta[meta['group'] == 'Normal'].index

# 计算 FoldChange 和 P-value
res = pd.DataFrame(index=expr.index)
res['logFC'] = np.log2(expr[t_samples].mean(axis=1) / expr[n_samples].mean(axis=1))
res['pvalue'] = expr.apply(lambda row: stats.ttest_ind(row[t_samples], row[n_samples])[1], axis=1)

# 可视化：火山图
plt.figure(figsize=(8,6))
plt.scatter(res['logFC'], -np.log10(res['pvalue']), alpha=0.5, c=(res['pvalue']<0.05))
plt.title('Volcano Plot')
plt.savefig(snakemake.output.plot)
res.to_csv(snakemake.output.res)
