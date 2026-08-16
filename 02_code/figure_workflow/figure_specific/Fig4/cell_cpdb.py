import os

# 定义输入输出路径
meta_path = "meta.txt"
counts_path = "normalized_counts.txt"
out_path = "./cpdb_results"

# 检查路径是否存在
if not os.path.exists(out_path):
    os.makedirs(out_path)

# 执行 CellPhoneDB 统计学分析命令
# counts-data: 选择基因名类型（通常是 hgnc_symbol）
# iterations: 迭代次数，1000次是发表标准
# threads: 根据你的 CPU 核心数设置


cmd = f"python -m cellphonedb.cellphonedb_cli.cli method statistical_analysis meta.txt normalized_counts.txt \
        --output-path={out_path} \
        --counts-data=gene_symbol \
        --iterations=1000 \
        --threads=64"

print(f"正在启动 CellPhoneDB 分析...\n执行命令: {cmd}")
os.system(cmd)
