# 单细胞数据细胞数汇总

更新时间：2026-08-16

## 项目实际使用情况

| 分析阶段 | 文件 | 细胞数 | 用途 |
|---|---|---:|---|
| 原始输入 | `data/processed/pancreas_combined_raw.h5ad` | 96,063 | 当前项目实际导入的 35 个样本细胞总数 |
| QC 后 | `data/processed/pancreas_post_qc.h5ad` | 80,671 | 后续整合、聚类、细胞注释及下游单细胞分析实际使用的细胞数 |
| 原始论文报告 | Peng et al., 2019 | 57,530 | 原始研究报道的细胞数，不是当前项目文件中的实际细胞数 |

## 全文推荐使用的数字

- 原始导入细胞数：**96,063**
- QC 后、下游分析实际使用细胞数：**80,671**
- QC 移除细胞数：**15,392**
- QC 保留比例：**83.98%**
- 样本数：**35**（PDAC 肿瘤 T1–T24，正常胰腺 N1–N11）

## 推荐方法学表述

> We analyzed 96,063 single cells from 35 pancreatic samples. After quality-control filtering, 80,671 cells were retained for downstream analyses.

## 说明

`57,530` 是 Peng 等原始论文中报告的数据规模。当前项目导入的原始 `.h5ad` 文件包含 96,063 个细胞；经过项目设定的 QC 后，最终保留 80,671 个细胞。因此，若描述本项目全文的实际下游分析，应使用 **80,671 cells**，同时可在数据来源部分注明原始论文报告为 57,530 cells。
