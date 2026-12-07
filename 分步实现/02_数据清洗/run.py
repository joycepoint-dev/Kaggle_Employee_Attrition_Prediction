"""固定规则清洗：去除无用列，标签转换，保留审计 ID。"""
from common import LocalRun, DROP, ROW_ID, TARGET

def main():
    run = LocalRun(__file__)
    raw = run.read('raw.csv')
    assert raw.EmployeeNumber.is_unique, '员工编号应唯一'
    assert set(raw.Attrition.unique()) == {'Yes', 'No'}
    data = raw.drop(columns=DROP).copy()
    data.insert(0, ROW_ID, raw.EmployeeNumber)
    data[TARGET] = data[TARGET].map({'Yes': 1, 'No': 0})
    run.csv(data, 'cleaned.csv')
    run.json({'dropped': DROP, 'label_mapping': {'Yes': 1, 'No': 0}, 'audit_id': ROW_ID,
              'audit_id_source': 'EmployeeNumber', 'feature_count': len(data.columns) - 2}, 'cleaning_rules.json')
    run.finish('数据清洗', f'删除 {", ".join(DROP)}，将 Yes / No 转成 1 / 0。\n\n输出 `cleaned.csv`：{len(data)} 行、{len(data.columns)} 列，其中 30 列模型输入、1 列离职标签、1 列审计编号 `_row_id`。编号不作为预测特征。原始数据无缺失，没有删除员工或根据标签删异常值。')

if __name__ == '__main__':
    main()
