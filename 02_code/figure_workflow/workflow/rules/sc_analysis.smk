rule scanpy_workflow:
    input:
        sc_raw = config["sc_data"]
    output:
        umap = f"{config['output_dir']}/Fig1_scRNA/umap_markers.pdf",
        gene_list = "results/tables/candidate_genes.csv"
    log:
        "logs/sc_analysis.log"
    conda:
        "../config/environment.yaml"
    script:
        "../scripts/sc_analysis.py"