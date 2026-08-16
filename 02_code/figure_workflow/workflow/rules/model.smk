rule ml_training:
    input:
        bulk_data = config["raw_data"],
        candidates = "results/tables/candidate_genes.csv"
    output:
        metrics = f"{config['output_dir']}/Fig2_Model/model_performance.png",
        shap_plot = f"{config['output_dir']}/Fig2_Model/shap_importance.pdf",
        model_file = "results/models/best_rf_model.pkl"
    script:
        "../scripts/ml_train.py"


# 规则：使用LASSO筛选特征
rule lasso_feature_selection:
    input:
        tpm_matrix = "results/bulk/processed/tpm_matrix.tsv",
        clinical = "results/bulk/processed/clinical_info.tsv"
    output:
        coeff_plot = "results/fig2/lasso_coeff.png",
        selected_genes = "results/model/lasso_selected_genes.txt"
    resources:
        gpu=1, # 申请1块GPU
        mem_mb=32000 # 申请32GB内存
    conda:
        "../envs/model_train.yaml" # 指定Conda环境
    script:
        "../scripts/train_lasso.py" # 执行具体的Python脚本

# 规则：训练随机森林模型（可并行于LASSO）
rule train_random_forest:
    input:
        features = rules.lasso_feature_selection.output.selected_genes,
        matrix = "results/bulk/processed/tpm_matrix.tsv"
    output:
        model = "results/model/rf_model.pkl",
        importance = "results/fig2/feature_importance.pdf"
    resources:
        gpu=1,
        mem_mb=16000
    threads: 8 # 申请8个CPU线程
    conda:
        "../envs/model_train.yaml"
    shell:
        "python ../scripts/train_rf.py --threads {threads} --input {input.matrix} --features {input.features} --model {output.model}"