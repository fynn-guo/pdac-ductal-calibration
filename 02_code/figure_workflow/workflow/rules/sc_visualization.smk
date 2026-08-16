rule sc_viz:
    input:
        "results/Fig1_Integration/pancreas_integrated.h5ad"
    output:
        "results/Fig1_Integration/pancreas_final_clusters.h5ad"
    params:
        resolution = 0.5  # 你可以调整这个值来改变分群的细致程度
    script:
        "../scripts/scRNA_step3_clustering_markers.py"


rule find_markers:
    input:
        adata = "results/Fig1_Integration/pancreas_final_clusters.h5ad"
    output:
        csv = "results/Fig1_Integration/all_markers_18_clusters.csv",
        json = "results/Fig1_Integration/top10_markers.json" # 可选：用于下游快速绘图
    params:
        method = "wilcoxon", # 推荐使用 Wilcoxon 秩和检验
        top_n = 50          # 每个 Cluster 保存前 50 个基因
    resources:
        mem_mb = 32000      # 8w 细胞计算差异基因约需 32GB 内存
    log:
        "logs/find_markers.log"
    script:
        "../scripts/scRNA_step4_find_markers.py"