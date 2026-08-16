import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

# 加载数据（包含生存时间、生存状态、模型预测的高/低风险分组）
df = pd.read_csv(snakemake.input.data)

kmf = KaplanMeierFitter()
T = df['OS_time'] # 生存时间
E = df['OS_status'] # 事件（1=死亡，0=删失）

# 绘制高风险组
idx = (df['risk_group'] == 'High')
kmf.fit(T[idx], event_observed=E[idx], label='High Risk')
ax = kmf.plot_survival_function(color='red')

# 绘制低风险组
kmf.fit(T[~idx], event_observed=E[~idx], label='Low Risk')
ax = kmf.plot_survival_function(ax=ax, color='blue')

# 计算 Log-rank P值
results = logrank_test(T[idx], T[~idx], E[idx], E[~idx])
plt.title(f"P-value: {results.p_value:.4f}")
plt.xlabel("Days")
plt.ylabel("Overall Survival")

plt.savefig(snakemake.output.survival_pdf)