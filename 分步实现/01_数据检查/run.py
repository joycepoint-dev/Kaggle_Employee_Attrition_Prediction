"""读取本文件夹 raw.csv，核对数据结构、缺失和标签比例。"""
from common import LocalRun, pd, plt, markdown_table

def main():
    run = LocalRun(__file__)
    data = run.read('raw.csv')
    summary = pd.DataFrame({'field': data.columns, 'dtype': data.dtypes.astype(str),
                            'missing': data.isna().sum(), 'unique': data.nunique()}).reset_index(drop=True)
    run.csv(summary, 'tables/field_summary.csv')
    run.csv(data.describe(include='all').reset_index(), 'tables/descriptive_statistics.csv')
    counts = data.Attrition.value_counts().rename_axis('Attrition').reset_index(name='count')
    counts['ratio'] = counts['count'] / len(data)
    run.csv(counts, 'tables/class_counts.csv')
    report = {'rows': len(data), 'columns': len(data.columns), 'missing_cells': int(data.isna().sum().sum()),
              'duplicate_rows': int(data.duplicated().sum()),
              'constant_columns': summary.loc[summary.unique == 1, 'field'].tolist()}
    run.json(report, 'data_quality.json')
    plt.figure(figsize=(6, 5))
    plt.pie(counts['count'], labels=counts.Attrition.map({'No': '未离职', 'Yes': '已离职'}), autopct='%1.2f%%',
            startangle=90, colors=['#4776a8', '#e99a45'], wedgeprops={'edgecolor': 'white'})
    plt.title(f'原始数据离职比例（{len(data)} 人）')
    run.figure('attrition_distribution.png')
    run.finish('数据检查', f'共 {len(data)} 行、{len(data.columns)} 列。缺失单元格 {report["missing_cells"]} 个，完全重复记录 {report["duplicate_rows"]} 条。\n\n{markdown_table(counts)}\n\n恒定字段：' + '、'.join(report['constant_columns']) + '。本步骤只做数据质量检查，不选择模型或特征。')

if __name__ == '__main__':
    main()
