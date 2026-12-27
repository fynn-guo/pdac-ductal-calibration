set -e
export PATH=$HOME/miniconda3/envs/pyscenic/bin:$PATH
f=../results/Fig3
pyscenic grn strict.tsv $f/hs_tfs_upper.txt --num_workers 10 --seed 42 -o adj.tsv
pyscenic ctx adj.tsv $f/*rankings.feather --annotations_fname $f/*tbl --expression_mtx_fname strict.tsv --num_workers 8 --mode custom_multiprocessing -o reg.csv
pyscenic aucell strict.tsv reg.csv --num_workers 8 -o auc.csv
