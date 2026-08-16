"""
PDAC Biomarker Project - Global Style Configuration
Author: Fynn Guo (郭雪飞)
Date: 2026-04-06
"""

# 1. 核心细胞类型颜色字典 (同一类型在 Fig 1-6 永远保持一致)
# 使用 Nature Publishing Group (NPG) 风格配色
CELL_TYPE_ANNOTATION = {
    "0": "Ductal (Normal-like)", "1": "Ductal (Malignant)", 
    "2": "Endothelial", "3": "Fibroblasts", "4": "Stellate Cells",
    "5": "Macrophages", "6": "Acinar Cells", "7": "T cells",
    "8": "B cells", "9": "Endothelial", "10": "Endocrine",
    "11": "B cells", "12": "Stress-response", "13": "Plasma Cells",
    "14": "Tuft Cells", "15": "Ductal (EMT-like)", "16": "Schwann Cells",
    "17": "mregDCs"
}

# 2. 定义全局颜色调色板 (Key 必须与注释后的名称严格对应)
# 配色参考：NPG (Nature Publishing Group) + 针对 PDAC 优化的自定义色阶
CELL_TYPE_PALETTE = {
    # --- 上皮/导管谱系 (红色 & 暖色系 - 突出肿瘤属性) ---
    "Ductal (Malignant)": "#DC0000FF",  # 鲜红 (核心肿瘤)
    "Ductal (Normal-like)": "#F39B7F99", # 浅三文鱼色 (类正常导管)
    "Ductal (EMT-like)": "#841F27FF",    # 深酒红 (侵袭性强)
    "Acinar Cells": "#E64B35FF",        # 橙红 (外分泌)
    "Endocrine": "#B09C85FF",           # 浅棕 (内分泌)
    "Tuft Cells": "#7E6148FF",          # 深木色 (罕见群)

    # --- 免疫谱系 (蓝色 & 蓝绿系 - 区分不同免疫功能) ---
    "T cells": "#4DBBD5FF",             # 天蓝 (CD3+)
    "B cells": "#3C5488FF",             # 靛蓝 (CD19+)
    "Plasma Cells": "#00A087FF",        # 墨绿 (浆细胞 - 与 B 接近但有别)
    "Macrophages": "#8491B4FF",         # 灰蓝 (抗原呈递)
    "mregDCs": "#91D1C2FF",             # 浅薄荷绿 (成熟调节 DC)
    "NK cells": "#4DBBD599",            # 半透明蓝

    # --- 间质/神经谱系 (绿色 & 灰色系) ---
    "Fibroblasts": "#00468BFF",         # 深海军蓝 (CAF)
    "Stellate Cells": "#ADB6B6FF",      # 银灰色 (星状细胞/周细胞)
    "Endothelial": "#7B4173FF",         # 紫色 (血管内皮 - 在冷暖色间取平衡)
    "Schwann Cells": "#808180FF",       # 中灰色 (神经鞘)
    
    # --- 状态与质量控制 ---
    "Stress-response": "#CCCCCCFF",     # 极浅灰 (应激细胞)
    "Unknown": "#000000FF"              # 黑色
}

# 2. 样本与分组颜色 (Fig 1B/C 使用)
GROUP_PALETTE = {
    "Tumor": "#BC3C29",             # 癌症组
    "Normal": "#0072B5"             # 对照组
}

# 3. 出版级绘图参数 (对接 imhi_visual_engine)
PUBLICATION_CONFIG = {
    "journal": "nature",            # 默认遵循 Nature 规范
    "dpi": 700,                     # 投稿级清晰度
    "vector_format": "pdf",         # AI 组图必须使用 PDF
    "font_family": "Arial",         # 顶刊通用字体
    "font_size": {
        "label": 8,                 # 轴标签字号
        "title": 10,                # 标题字号
        "legend": 7                 # 图例字号
    },
    "figure_size": {
        "single_column": (3.5, 3.5), # 单栏宽度 (英寸)
        "double_column": (7.2, 5.0)  # 双栏宽度
    },
    "umap_point_size": 1.2,         # 针对 8w 细胞优化的点大小
    "umap_alpha": 0.8               # 透明度，增强密度感
}

# 4. 辅助函数：确保配色完整性
def get_color_list(categories):
    """根据输入的类别列表，按顺序返回颜色列表，防止 Scanpy 颜色错位"""
    return [CELL_TYPE_PALETTE.get(cat, "#CCCCCC") for cat in categories]