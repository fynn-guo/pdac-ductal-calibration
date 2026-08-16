# ❌ 千万不要在这里写 rule all
# 只写具体的任务逻辑
# rule sc_qc:
#     input:
#         "results/Fig1_Integration/pancreas_combined_raw.h5ad"
#     output:
#         "data/processed/pancreas_post_qc.h5ad"
#     conda:
#         "../config/environment.yaml"
#     script:
#         "../scripts/scRNA_step1_qc.py"


rule run_scvi:
    input:
        "data/processed/pancreas_post_qc.h5ad"
    output:
        "results/Fig1_Integration/pancreas_integrated.h5ad"
    threads: 8      # CPU 读取数据的线程数
    resources:
        gpu=1,       # 标记需要 1 块 GPU
        mem_mb=64000 # 申请 64GB 内存
    # conda:
    #     "../config/environment.yaml"
    script:
        "../scripts/scRNA_step2_scvi.py"

# rule scvi_integration:
#     input:
#         all_samples = expand("data/processed/qc/{sample}_cleaned.h5ad", sample=config["samples"])
#     output:
#         integrated_h5ad = "data/processed/integrated_pancreas.h5ad"
#     script:
#         "../scripts/scvi_integration.py"