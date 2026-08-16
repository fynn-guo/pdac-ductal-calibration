import scanpy as sc
import pandas as pd
import json
import os

def export_markers(adata_path, output_csv, output_json, method, top_n):
    # 1. 加载数据
    adata = sc.read_h5ad(adata_path)
    
    # 2. 差异表达分析 (1 vs All)
    print(f"Ranking genes using {method}...")
    sc.tl.rank_genes_groups(adata, 'leiden', method=method, key_added="rank_markers")
    
    # 3. 提取结果并整理为长表
    result = adata.uns['rank_markers']
    groups = result['names'].dtype.names
    
    # 构建 DataFrame：包含 基因名, LogFoldChange, P-val, Adj-P-val
    marker_list = []
    for group in groups:
        df = pd.DataFrame({
            'cluster': group,
            'gene': result['names'][group],
            'logfoldchange': result['logfoldchanges'][group],
            'pvals': result['pvals'][group],
            'pvals_adj': result['pvals_adj'][group]
        })
        marker_list.append(df.head(top_n))
    
    full_df = pd.concat(marker_list)
    
    # 保存完整 CSV
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    full_df.to_csv(output_csv, index=False)
    
    # 4. 提取每个 Cluster 的 Top 10 存入 JSON (方便 Jupyter 调用绘图)
    top10_dict = {}
    for group in groups:
        top10_dict[group] = list(result['names'][group][:10])
    
    with open(output_json, 'w') as f:
        json.dump(top10_dict, f)

if __name__ == "__main__":
    export_markers(
        adata_path = snakemake.input.adata,
        output_csv = snakemake.output.csv,
        output_json = snakemake.output.json,
        method = snakemake.params.method,
        top_n = snakemake.params.top_n
    )