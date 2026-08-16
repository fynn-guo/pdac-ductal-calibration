from cellphonedb.src.core.methods import cpdb_statistical_analysis_method
import os

# 1. 确保结果文件夹存在
out_path = './cpdb_results'
if not os.path.exists(out_path):
    os.makedirs(out_path)

# 2. 调用分析方法
# 请确保 'cellphonedb.zip' 已经下载并放在当前工作目录下
cpdb_results = cpdb_statistical_analysis_method.call(
    cpdb_file_path = 'cellphonedb.zip',       # 数据库文件路径
    meta_file_path = 'meta.txt',             # 之前导出的 meta 文件
    counts_file_path = 'normalized_counts.txt', # 之前导出的 count 文件
    counts_data = 'hgnc_symbol',             # 注意：如果你导出的是 Symbol，建议设为 'gene_symbol'
    active_tfs_file_path = None,             # 如果你有 TF 数据可以加入，暂时填 None
    iterations = 1000,                       # 发表级迭代次数
    threshold = 0.05,                         # 表达比例阈值 (10%)
    pvalue=0.1,
    threads = 64,                            # 线程数
    output_path = out_path,                  # 结果保存路径
    separator = '\t',                        # 文件分隔符
    debug = False                            # 是否显示调试信息
)

print("CellPhoneDB 分析完成！结果已保存至 ./cpdb_results")
