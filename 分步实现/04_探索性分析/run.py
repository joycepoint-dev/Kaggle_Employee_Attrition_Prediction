"""只使用本地训练集，绘制原文中的分布、箱线、相关性图。"""
import math
from common import LocalRun, xy, pd, plt, sns, markdown_table

def main():
    run = LocalRun(__file__)
    data = run.read('train_clean.csv')
    x, y = xy(data)
    numeric = x.select_dtypes(include='number').columns.tolist()
    categorical = [c for c in x if c not in numeric]
    rows = math.ceil(len(numeric) / 4)
    fig, axes = plt.subplots(rows, 4, figsize=(18, rows * 3))
    for ax, col in zip(axes.flat, numeric):
        sns.histplot(data=data, x=col, bins=20, ax=ax, color='#4776a8')
        ax.set_title(col); ax.set_xlabel(''); ax.set_ylabel('人数')
    for ax in list(axes.flat)[len(numeric):]: ax.set_visible(False)
    fig.suptitle('数值字段分布（仅训练集）', fontsize=18)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); run.figure('numeric_distributions.png')
    fig, axes = plt.subplots(rows, 4, figsize=(18, rows * 3))
    for ax, col in zip(axes.flat, numeric):
        sns.boxplot(data=data, x='Attrition', y=col, ax=ax, color='#8cb9d8', fliersize=2)
        ax.set_title(col); ax.set_xlabel('0 未离职 / 1 已离职'); ax.set_ylabel('')
    for ax in list(axes.flat)[len(numeric):]: ax.set_visible(False)
    fig.suptitle('数值字段与离职情况（仅训练集）', fontsize=18)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); run.figure('attrition_boxplots.png')
    corr = data[numeric + ['Attrition']].corr()
    run.csv(corr.reset_index(), 'tables/correlation_matrix.csv')
    plt.figure(figsize=(16, 13))
    sns.heatmap(corr, cmap='RdBu_r', center=0, vmin=-1, vmax=1, annot=True, fmt='.2f', annot_kws={'size': 6})
    plt.title('数值字段相关性（仅训练集）'); run.figure('correlation_heatmap.png')
    assoc = corr['Attrition'].drop('Attrition').rename('correlation').rename_axis('feature').reset_index()
    assoc['absolute_correlation'] = assoc.correlation.abs()
    assoc = assoc.sort_values('absolute_correlation', ascending=False)
    run.csv(assoc, 'tables/attrition_correlations.csv')
    rates = []
    fig, axes = plt.subplots(4, 2, figsize=(15, 18))
    for ax, col in zip(axes.flat, categorical):
        group = data.groupby(col, observed=True).Attrition.agg(['mean', 'count']).reset_index()
        rates.append(group.rename(columns={col: 'category', 'mean': 'attrition_rate'}).assign(feature=col))
        sns.barplot(data=group, y=col, x='mean', ax=ax, color='#4776a8')
        ax.set_xlim(0, max(0.5, group['mean'].max() + 0.05)); ax.set_title(col)
        ax.set_ylabel(''); ax.set_xlabel('离职比例')
    for ax in list(axes.flat)[len(categorical):]: ax.set_visible(False)
    fig.tight_layout(); run.figure('categorical_attrition_rates.png')
    run.csv(pd.concat(rates, ignore_index=True), 'tables/categorical_attrition_rates.csv')
    run.finish('探索性分析', f'使用 {len(data)} 名训练员工，分析 {len(numeric)} 个数值字段和 {len(categorical)} 个类别字段。\n\n以下是与离职标签绝对相关性最高的 8 个数值字段：\n\n{markdown_table(assoc.head(8))}\n\n相关性反映样本关联，不代表因果关系。保留所有清洗后的输入特征，没有根据这些图进行额外筛选。原文只提到可考虑 log1p，没有实际执行，因此本复现也不增加该变换。\n\n![相关性热力图](plots/correlation_heatmap.png)')

if __name__ == '__main__':
    main()
