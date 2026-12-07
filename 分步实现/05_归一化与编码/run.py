"""只在训练集拟合 MinMaxScaler 和 OneHotEncoder，然后转换测试集。"""
import joblib
from common import LocalRun, xy, preprocessor_for, TARGET, ROW_ID, assert_disjoint, pd, np

def main():
    run = LocalRun(__file__)
    train, test = run.read('train_clean.csv'), run.read('test_clean.csv')
    assert_disjoint(train, test)
    x_train, y_train = xy(train); x_test, y_test = xy(test)
    prep = preprocessor_for(x_train)
    train_x = prep.fit_transform(x_train)
    test_x = prep.transform(x_test)
    for original, transformed, filename in [(train, train_x, 'train_encoded.csv'), (test, test_x, 'test_encoded.csv')]:
        assert np.isfinite(transformed.to_numpy()).all()
        result = transformed.reset_index(drop=True).copy()
        result.insert(0, TARGET, original[TARGET].to_numpy())
        result.insert(0, ROW_ID, original[ROW_ID].to_numpy())
        run.csv(result, filename)
    joblib.dump(prep, run.output('preprocessor.joblib'))
    run.json({'features': train_x.columns.tolist(), 'feature_count': len(train_x.columns)}, 'feature_names.json')
    numeric_cols = prep.transformers_[0][2]
    scaler = prep.named_transformers_['numeric'].named_steps['scale']
    run.csv(pd.DataFrame({'feature': numeric_cols, 'training_min': scaler.data_min_, 'training_max': scaler.data_max_}), 'tables/scaling_parameters.csv')
    run.finish('归一化与独热编码', f'数值字段使用训练集的最小值和最大值缩放；类别字段使用训练集学习独热编码，未知类别忽略。\n\n输出 {len(train_x.columns)} 个模型特征。CSV 额外包含 `Attrition` 和 `_row_id`，因此总列数为 {len(train_x.columns) + 2}（原文的 52 列加 1 列审计编号）。\n\n训练集 {len(train)} 行、测试集 {len(test)} 行。`preprocessor.joblib` 保存已拟合的变换器。测试值超出训练范围时，归一化结果可能小于 0 或大于 1，这是正常情况，不使用测试信息重新拟合或强行裁剪。')

if __name__ == '__main__':
    main()
