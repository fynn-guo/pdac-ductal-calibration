import requests
import json
import os

def download_tcga_data(project_id, output_path):
    # 第一步：根据 Project ID 搜索文件 UUID (以 Transcriptome Profiling 为例)
    files_endpt = "https://api.gdc.cancer.gov/files"
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": [project_id]}},
            {"op": "==", "content": {"field": "files.analysis.workflow_type", "value": "STAR - Counts"}},
            {"op": "==", "content": {"field": "files.data_type", "value": "Gene Expression Quantification"}}
        ]
    }
    
    params = {"filters": json.dumps(filters), "fields": "file_id", "size": "10"} # 演示仅下10个
    response = requests.get(files_endpt, params=params).json()
    file_ids = [f["file_id"] for f in response["data"]["hits"]]
    
    # 第二步：下载文件
    data_endpt = "https://api.gdc.cancer.gov/data"
    params = {"ids": file_ids}
    with requests.post(data_endpt, data=json.dumps(params), stream=True) as r:
        with open(output_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)

if __name__ == "__main__":
    download_tcga_data("TCGA-PAAD", "data/raw/tcga_paad_raw.tar.gz")