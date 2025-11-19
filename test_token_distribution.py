import pandas as pd
import numpy as np
from transformers import AutoTokenizer

# 1. Batch-load tokenizer
tokenizer = AutoTokenizer.from_pretrained('/Data/public/Qwen2.5-3B-Instruct-AWQ', use_fast=True)

# 2. Combined data loading
def load_data(path):
    df = pd.read_pickle(path)
    return df.loc[df["is_complete"] == 1, ['id', 'response']].copy()

data = pd.concat([
    load_data("raw_data/prefill_duration_bsz/results.pkl"),
    load_data("raw_data/decode_duration_bsz/results.pkl")
])

# 重置索引以避免重复索引问题
data.reset_index(drop=True, inplace=True)

# 3. Batch tokenization
texts = data["response"].tolist()
batch_encodings = tokenizer.batch_encode_plus(
    texts,
    add_special_tokens=False,
    return_attention_mask=False
)
token_lengths = [len(enc) for enc in batch_encodings['input_ids']]
data['response_len'] = token_lengths

# 4. Log转换
data['log_len'] = np.log(data['response_len'])

# 5. 在组内识别并标记异常值（避免索引问题）
data['is_outlier'] = False

# 分组处理
for id_val, group in data.groupby('id'):
    if len(group) < 5:  # 小样本组不进行异常值检测
        continue
        
    # 计算组内的四分位数
    Q1 = group['log_len'].quantile(0.25)
    Q3 = group['log_len'].quantile(0.75)
    IQR = Q3 - Q1
    
    # 计算异常值边界
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # 标记异常值
    outlier_mask = ((data['log_len'] < lower_bound) | (data['log_len'] > upper_bound)) & (data['id'] == id_val)
    data.loc[outlier_mask, 'is_outlier'] = True

# 6. 使用非异常值计算组统计量
# 创建log_len的副本，异常值设为NaN
log_len_no_outliers = data['log_len'].copy()
log_len_no_outliers.loc[data['is_outlier']] = np.nan

# 计算排除异常值后的均值和标准差
filtered_means = log_len_no_outliers.groupby(data['id']).transform('mean')
filtered_stds = log_len_no_outliers.groupby(data['id']).transform('std')

# 处理标准差为0或NaN的情况
filtered_stds = filtered_stds.replace(0.0, 1.0).fillna(1.0)

# 7. 使用排除异常值后的统计量进行标准化
data['norm_len'] = (data['log_len'] - filtered_means) / filtered_stds

# 8. 清理临时列
data.drop(columns=['log_len', 'is_outlier'], inplace=True)

print(data.head(1))


merged_data = data[['id']].copy()
merged_data['response_len'] = data['norm_len']
merged_data


import seaborn as sns
import matplotlib.pyplot as plt

# 设置matplotlib以支持中文显示（如果需要）
plt.rcParams['font.sans-serif'] = ['SimHei']  # 或者其他你系统中有的中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 绘制总体分布
plt.figure(figsize=(12, 7))
sns.histplot(merged_data['response_len'], kde=True, bins=50, stat="density")
plt.title('所有问题相对回答长度的总体分布', fontsize=16)
plt.xlabel('归一化回答Token长度 (Normalized Response Token Length)', fontsize=12)
plt.ylabel('密度 (Density)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()


# 获取所有唯一的prompt id
unique_ids = merged_data['id'].unique()

# 随机选择4个prompt id进行比较
# 如果id总数少于4，则选择所有id
num_samples = min(20, len(unique_ids))
sample_ids = np.random.choice(unique_ids, num_samples, replace=False)

# 绘制比较图
plt.figure(figsize=(14, 8))

# 1. 绘制总体KDE曲线作为背景
sns.kdeplot(merged_data['response_len'], color='black', linewidth=3, label='总体分布 (Overall Distribution)', linestyle='--')

# 2. 循环绘制每个样本prompt的KDE曲线
for prompt_id in sample_ids:
    subset = merged_data[merged_data['id'] == prompt_id]
    sns.kdeplot(subset['response_len'], label=f'Prompt ID: {prompt_id}', linewidth=2)

plt.title('抽样问题与总体相对长度分布的比较', fontsize=16)
plt.xlabel('归一化回答Token长度 (Normalized Response Token Length)', fontsize=12)
plt.ylabel('密度 (Density)', fontsize=12)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

from scipy.stats import ks_2samp
import pandas as pd

# 存储每个prompt的检验结果
ks_results = []

# 获取所有唯一的prompt id
unique_ids = merged_data['id'].unique()

# 总体数据（用于与每个prompt比较）
overall_data = merged_data['response_len']

for prompt_id in unique_ids:
    # 当前prompt的数据
    sample1 = merged_data[merged_data['id'] == prompt_id]['response_len']
    
    # 除了当前prompt以外的所有其他数据
    # 这样做可以避免样本与总体的高度相关性，是更严格的比较
    sample2 = merged_data[merged_data['id'] != prompt_id]['response_len']
    
    # 如果样本量太小，跳过检验
    if len(sample1) < 10 or len(sample2) < 10:
        continue
        
    # 执行双样本K-S检验
    ks_statistic, p_value = ks_2samp(sample1, sample2)
    
    ks_results.append({
        'id': prompt_id,
        'ks_statistic': ks_statistic,
        'p_value': p_value
    })

# 将结果转换为DataFrame方便分析
ks_results_df = pd.DataFrame(ks_results)

# 打印一些结果
print("K-S检验结果概览:")
print(ks_results_df.head())

print("\nP-value分布描述:")
print(ks_results_df['p_value'].describe())

# 核心结论：计算p-value小于0.05的比例
alpha = 0.05
significant_diff_count = (ks_results_df['p_value'] < alpha).sum()
total_prompts = len(ks_results_df)
percentage_diff = (significant_diff_count / total_prompts) * 100

print(f"\n在 {total_prompts} 个Prompt中，有 {significant_diff_count} 个 ({percentage_diff:.2f}%) 的分布与总体存在统计学上的显著差异 (p < {alpha}).")