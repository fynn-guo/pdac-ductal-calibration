import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import RocCurveDisplay
import shap
import matplotlib.pyplot as plt

# 1. 加载数据
data = pd.read_csv(snakemake.input.bulk_data, index_col=0)
candidates = pd.read_csv(snakemake.input.candidates)['gene_symbol'].tolist()

# 筛选单细胞识别出的特征
X = data[candidates]
y = data['label'] # 肿瘤 vs 正常

# 2. 训练模型
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=snakemake.config['ml']['test_size']
)

model = RandomForestClassifier(n_estimators=snakemake.config['ml']['n_estimators'])
model.fit(X_train, y_train)

# 3. 绘制 ROC 曲线
RocCurveDisplay.from_estimator(model, X_test, y_test)
plt.savefig(snakemake.output.metrics)
plt.close()

# 4. SHAP 解释
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test, show=False)
plt.savefig(snakemake.output.shap_plot)
