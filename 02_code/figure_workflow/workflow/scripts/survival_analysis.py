from lifelines import KaplanMeierFitter
import matplotlib.pyplot as plt
import pandas as pd

expr = pd.read_csv(snakemake.input.expr, index_col=0)
meta = pd.read_csv(snakemake.input.meta, index_col=0)

# 假设你的 DLINP 模型识别出某个高权重基因 "GENE_X"
gene_name = "MET" # 胰腺癌高表达基因示例
gene_expr = expr.loc[gene_name, meta[meta['group']=='Tumor'].index]
median_val = gene_expr.median()

# 分为高表达和低表达组
km_data = meta.loc[gene_expr.index].copy()
km_data['expression_level'] = gene_expr.apply(lambda x: 'High' if x > median_val else 'Low')

kmf = KaplanMeierFitter()
for label, df in km_data.groupby('expression_level'):
    kmf.fit(df['time'], event_observed=df['status'], label=label)
    kmf.plot_survival_function()

plt.title(f'Survival Analysis for {gene_name}')
plt.savefig(snakemake.output.plot)