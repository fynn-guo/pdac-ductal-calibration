import scanpy as sc
import pandas as pd
import os
import sys

def run_clustering_and_markers(input_path, output_path, res=0.5):
    print(f"Loading integrated data from {input_path}...")
    adata = sc.read_h5ad(input_path)

    # 1. 预处理：绘图前必须进行标准化（scVI输出的是隐变量，绘图需用表达量）
    print("Normalizing and Log-transforming for visualization...")
    # 备份 raw counts 用于后续可能的差异表达计算
    adata.raw = adata 
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    # 缩放数据，均值为0，方差为1（对画热图和某些聚类有帮助）
    sc.pp.scale(adata, max_value=10)

    # 2. 构建邻面图与聚类
    # 关键：必须使用 scVI 的潜在空间 X_scVI
    print(f"Computing neighbors and Leiden clustering (res={res})...")
    sc.pp.neighbors(adata, use_rep="X_scVI", n_neighbors=15, n_pcs=30)
    sc.tl.leiden(adata, resolution=res, key_added="leiden")
    sc.tl.umap(adata, min_dist=0.3)

    # 3. 寻找各群的 Marker 基因 (Differential Expression)
    print("Ranking genes for clusters...")
    # 使用 Wilcoxon 秩和检验，这是 SCI 论文最常用的稳健方法
    sc.tl.rank_genes_groups(adata, 'leiden', method='wilcoxon')
    
    # 导出 Marker 列表供后续补充材料使用
    result_dir = os.path.dirname(output_path)
    marker_df = pd.DataFrame(adata.uns['rank_genes_groups']['names']).head(50)
    marker_df.to_csv(f"{result_dir}/leiden_markers_top50.csv")

    # 4. 自动化绘图 (Figure 1 核心素材)
    print("Generating diagnostic plots...")
    sc.settings.figdir = result_dir
    
    # 设置全局绘图参数
    sc.set_figure_params(dpi=700, frameon=False, vector_friendly=True, format='pdf')

    print("Generating diagnostic plots...")
    # A. 基础 UMAP (Leiden, Sample, Group)
    # 分开保存以避免参数冲突
    sc.pl.umap(adata, color='leiden', save="_leiden.pdf", show=False)
    sc.pl.umap(adata, color='sample', save="_sample.pdf", show=False)
    # sc.pl.umap(adata, color='group', palette='npg', save="_group.pdf", show=False)
    
    # A. UMAP 分群图
    # sc.pl.umap(adata, color=['leiden', 'sample', 'group'], 
    #            save="_clusters_integration.pdf", show=False)
    
    # B. 差异表达点图
    # sc.pl.rank_genes_groups_dotplot(adata, n_genes=3, key='rank_genes_groups', 
    #                                 save="_top_markers_dotplot.pdf", show=False)
    
    # B. 经典胰腺癌 Marker 验证图 (Ductal, Immune, Stroma)
    # 这些基因是 PDAC Figure 1 的标准配置
    pdac_markers = {
        "Epithelial/Ductal": ["KRT19", "EPCAM", "SST"],
        "Immune (CD45+)": ["PTPRC", "CD3", "CD14"],
        "Stroma/CAF": ["COL1A1", "ACTA2", "PECAM1"],
        "Proliferating": ["MKI67"]
    }
    # 过滤掉不在数据中的基因
    available_markers = {k: [g for g in v if g in adata.var_names] for k, v in pdac_markers.items()}
    
    # sc.pl.dotplot(adata, available_markers, groupby='leiden', 
    #               save="_pdac_marker_dotplot.pdf", show=False)

    

    # 5. 保存结果
    print(f"Saving final clustered data to {output_path}...")
    adata.write_h5ad(output_path)

if __name__ == "__main__":
    if 'snakemake' in globals():
        run_clustering_and_markers(
            input_path=snakemake.input[0],
            output_path=snakemake.output[0],
            res=snakemake.params.get("resolution", 0.5)
        )