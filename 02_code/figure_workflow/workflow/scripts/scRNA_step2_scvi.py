import scanpy as sc
import scvi
import torch
import os
import sys

# 1. 环境与日志配置
scvi.settings.seed = 42
# 针对 A100 的高性能张量核心配置
torch.set_float32_matmul_precision('high') 

def run_scvi_integration(input_path, output_path, n_hvg=3000):
    # 加载数据
    print(f"Loading data from {input_path}...")
    adata = sc.read_h5ad(input_path)
    
    # 2. 预处理：scVI 必须使用 Raw Counts
    # 确保 var_names 唯一，防止训练报错
    adata.var_names_make_unique()
    
    # 备份原始计数到 raw，并在 X 中保留 counts
    adata.raw = adata
    
    # 筛选高变基因 (HVG)
    # 对于多样本整合，建议使用 seurat_v3 方法（针对 count 数据）
    print(f"Selecting top {n_hvg} HVGs...")
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_hvg,
        subset=True,
        layer="counts" if "counts" in adata.layers else None,
        flavor="seurat_v3",
        batch_key="sample" # 假设你的 obs 中有 sample_name 区分 35 个样本
    )

    # 3. 建立 scVI 模型
    # 显式指定 batch_key 是矫正批次效应的核心
    scvi.model.SCVI.setup_anndata(
        adata, 
        batch_key="sample",
        # 如果有其他协变量（如不同技术平台），可以加到 categorical_covariate_keys
    )

    # 针对 A100 优化的模型参数
    # n_latent: 潜空间维度，10-30 之间通常足够
    model = scvi.model.SCVI(adata, n_layers=2, n_latent=30, gene_likelihood="nb")

    # 4. 训练模型（带 EarlyStopping）
    print("Starting scVI training...")

    model.train(
        max_epochs=400,
        early_stopping=True,
        early_stopping_patience=15,
        # 新版用法：使用 accelerator 指定硬件，devices 指定数量
        accelerator="gpu", 
        devices=1,
        batch_size=1024,
        plan_kwargs={"lr": 1e-3}
    )

    # 5. 获取整合后的潜空间表示
    # 这就是 Figure 1 中 UMAP 的输入基础
    adata.obsm["X_scVI"] = model.get_latent_representation()

    # 6. 保存模型与结果
    # 建议保存模型，方便后续补充样本或查询差异基因
    model_dir = os.path.dirname(output_path) + "/scvi_model"
    model.save(model_dir, overwrite=True)
    
    print(f"Saving integrated adata to {output_path}...")
    adata.write_h5ad(output_path)

if __name__ == "__main__":
    # 兼容 Snakemake 接口
    if 'snakemake' in globals():
        run_scvi_integration(
            input_path=snakemake.input[0],
            output_path=snakemake.output[0]
        )
    else:
        # 手动测试用
        if len(sys.argv) > 2:
            run_scvi_integration(sys.argv[1], sys.argv[2])