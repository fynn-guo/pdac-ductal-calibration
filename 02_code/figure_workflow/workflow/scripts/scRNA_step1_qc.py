import scanpy as sc
import os

# Snakemake 自动传递 input 和 output 路径
adata = sc.read_h5ad(snakemake.input[0])

# 标准质控逻辑
adata.var['mt'] = adata.var_names.str.startswith('MT-')
# sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, inplace=True)
# 开启并行计算
sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, inplace=True, n_jobs=64)

# 胰腺癌组织建议保留线粒体 < 20%
mask = (adata.obs.pct_counts_mt < 20) & (adata.obs.n_genes_by_counts > 200)
adata = adata[mask, :].copy()
sc.pp.filter_genes(adata, min_cells=3)
# 打印进展
print(f"Cells remaining: {adata.n_obs}")

# 保存结果
os.makedirs(os.path.dirname(snakemake.output[0]), exist_ok=True)
adata.write(snakemake.output[0])