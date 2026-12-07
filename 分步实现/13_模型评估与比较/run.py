"""只读取复制到本目录的预测与指标，复核指标并比较模型。"""
from sklearn.metrics import roc_curve, precision_recall_curve
from model_common import metrics
from common import LocalRun, ROW_ID, xy, pd, np, plt, markdown_table

def main():
    run = LocalRun(__file__)
    test = run.read('test_encoded.csv')
    train = run.read('train_original.csv')
    metric_files = sorted(run.base.glob('input_*_metrics.csv'))
    prediction_files = sorted(run.base.glob('input_*_predictions.csv'))
    assert len(metric_files) == len(prediction_files) == 5, '需要五个模型步骤的完整输出副本'
    table = pd.concat([run.read(p.name) for p in metric_files], ignore_index=True)
    predictions = pd.concat([run.read(p.name) for p in prediction_files], ignore_index=True)
    assert table.model_id.is_unique
    assert set(table.model_id) == set(predictions.model_id)
    assert len(table) == 20, '应有 18 个实验配置及 2 个原文参数验证配置'
    checks = []
    for row in table.itertuples(index=False):
        part = predictions[predictions.model_id == row.model_id].reset_index(drop=True)
        assert part[ROW_ID].is_unique and part[ROW_ID].tolist() == test[ROW_ID].tolist()
        np.testing.assert_array_equal(part.y_true, test.Attrition)
        assert np.isfinite(part.probability).all() and part.probability.between(0, 1).all()
        # 决策树/随机森林在概率恰为 0.5 时默认选类别 0；逻辑回归也遵循自身 predict。
        expected = (part.probability > 0.5).astype(int)
        np.testing.assert_array_equal(part.y_pred, expected)
        recalculated = metrics(part.y_true, part.y_pred, part.probability)
        for key, value in recalculated.items():
            np.testing.assert_allclose(value, getattr(row, key), atol=1e-10)
        checks.append({'model_id': row.model_id, 'prediction_rows': len(part), 'metric_check': 'passed', 'same_test_ids': True})
    run.csv(pd.DataFrame(checks), 'tables/verification_results.csv')
    # 用训练集交叉验证 AP 确定候选；不按测试集成绩选模型。
    ordered = table.sort_values(['cv_average_precision', 'model_id'], ascending=[False, True]).reset_index(drop=True)
    best = ordered.iloc[0]
    best_predictions = predictions[predictions.model_id == best.model_id].copy()
    run.csv(best_predictions, 'selected_model_predictions.csv')
    run.json({'model_id': best.model_id, 'selection_rule': '最高训练集五折平均 average_precision；并列按 model_id 排序',
              'cv_average_precision': best.cv_average_precision, 'cv_ap_std': best.cv_ap_std,
              'threshold': 0.5, 'test_used_for_selection': False}, 'selected_model.json')
    baseline = metrics(test.Attrition, np.zeros(len(test), dtype=int), np.full(len(test), train.Attrition.mean()))
    run.csv(pd.DataFrame([{'model_id': 'always_no_attrition', **baseline}]), 'tables/majority_baseline.csv')
    run.csv(ordered, 'model_comparison.csv')
    display_cols = ['model_id', 'cv_average_precision', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'average_precision']
    chosen = ordered.head(6)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    for row in chosen.itertuples(index=False):
        part = predictions[predictions.model_id == row.model_id]
        fpr, tpr, _ = roc_curve(part.y_true, part.probability)
        precision, recall, _ = precision_recall_curve(part.y_true, part.probability)
        axes[0].plot(fpr, tpr, label=f'{row.model_id} ({row.roc_auc:.3f})')
        axes[1].plot(recall, precision, label=f'{row.model_id} ({row.average_precision:.3f})')
    axes[0].plot([0, 1], [0, 1], '--', color='gray', label='随机排序')
    axes[1].axhline(test.Attrition.mean(), linestyle='--', color='gray', label=f'基准 {test.Attrition.mean():.3f}')
    axes[0].set(xlabel='假阳性率 FPR', ylabel='真正率 TPR / 召回率', title='ROC 曲线（图例为 ROC-AUC）')
    axes[1].set(xlabel='召回率 Recall', ylabel='精确率 Precision', title='PR 曲线（图例为 AP）')
    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(fontsize=8, loc='lower left')
    fig.suptitle('按训练交叉验证 AP 选出的前六个配置：固定测试集表现', fontsize=15)
    fig.tight_layout(); run.figure('roc_and_pr_curves.png')
    compare = ordered.head(8).set_index('model_id')[['precision', 'recall', 'f1', 'roc_auc', 'average_precision']]
    ax = compare.plot.barh(figsize=(12, 8), width=0.8)
    ax.invert_yaxis(); ax.set_xlim(0, 1.03); ax.set_xlabel('测试集指标'); ax.set_ylabel('')
    ax.legend(loc='lower right', fontsize=8); ax.set_title('训练交叉验证 AP 前八个配置的测试表现')
    run.figure('metric_comparison.png')
    references = table[table.variant == 'article_params'][display_cols]
    body = f'''已完成 **20 个配置**：逻辑回归 3 个、决策树 6 个、随机森林默认参数 3 个、随机森林网格搜索 3 个、随机森林随机搜索 3 个，以及原文两组随机森林参数各 1 个。

所有模型使用同一份 {len(test)} 人测试集，其中离职 {int(test.Attrition.sum())} 人、未离职 {int((test.Attrition == 0).sum())} 人。全部预测记录、标签和评价指标已重新核对通过。

## 按训练交叉验证选择的候选模型

模型：**{best.model_id}**。训练集五折 AP 均值 **{best.cv_average_precision:.4f}**，折间标准差 **{best.cv_ap_std:.4f}**。先按训练交叉验证 AP 确定候选，再报告它的测试指标；没有使用测试集挑参数或阈值。

| 测试指标 | 结果 |
| --- | --- |
| 准确率 Accuracy | {best.accuracy:.2%} |
| 精确率 Precision | {best.precision:.2%} |
| 召回率 Recall | {best.recall:.2%} |
| F1 | {best.f1:.4f} |
| ROC-AUC | {best.roc_auc:.4f} |
| AP（PR 曲线的平均精确率摘要） | {best.average_precision:.4f} |

实际离职的 {int(test.Attrition.sum())} 人中，识别出 {int(best.tp)} 人，漏掉 {int(best.fn)} 人；未离职员工中，{int(best.fp)} 人被误报。预测为离职的人共有 {int(best.tp + best.fp)} 人。

## 全部结果

以下按训练交叉验证 AP 排序，所有数值保留 4 位小数。完整精度数据见 `model_comparison.csv`。

{markdown_table(ordered[display_cols])}

模型编号：08 逻辑回归；09 决策树；10 随机森林默认参数；11 网格搜索随机森林；12 随机搜索随机森林。original / under / over 分别表示原始比例、欠采样、过采样；article_params 表示原文参数。

![ROC 与 PR 曲线](plots/roc_and_pr_curves.png)

## 如何理解这些指标

- Accuracy：所有员工中预测正确的比例。
- Precision：预测会离职的人中，实际离职的比例。
- Recall：实际离职的人中，被识别出的比例。
- F1：精确率与召回率的调和平均。
- ROC-AUC：对离职与未离职员工进行概率排序的区分能力。
- AP：average_precision，作为 PR 曲线的摘要；不是梯形积分形式的 PR-AUC。样本不平衡时补充观察此指标。

全部预测“未离职”的基准模型准确率为 **{baseline['accuracy']:.2%}**，召回率为 **0%**，AP 为 **{baseline['average_precision']:.4f}**。因此不能只看准确率。

## 与原文结果的关系

原文报告欠采样随机森林的召回率为 92.85%，并将另一项 84.35% 混称为精准率/准确率。原文的数据划分允许训练员工出现在测试集中，不能把这些分数直接作为本复现的目标。

同样使用原文给出的两组参数、但纠正数据划分后的结果如下：

{markdown_table(references)}

保留的内容：MinMax 缩放、独热编码、随机欠采样与过采样、三类模型、网格搜索与随机搜索、混淆矩阵及 ROC-AUC。补充了 PR 曲线、AP、落盘模型、逐行预测和数据来源核验。

修正的内容：先分层划分固定测试集；所有学习到的预处理与采样在交叉验证训练折内执行；最终拟合使用本地处理后的 CSV；排除员工编号和标签；纠正逻辑回归过采样用错训练集、混淆矩阵轴标签和指标名称。统一种子为 42、交叉验证为五折，避免不同模型用不同验证划分。

默认 `standard` 模式缩小了树模型的参数搜索范围，完整范围见每个训练步骤的 `search_config.json`。`--search full` 可执行原文范围（将过时的 auto 替换为等价 sqrt，并去掉重复值）；本次还额外运行了原文 1500 棵和 1800 棵树的参数配置。

这些结果来自一次固定划分，候选模型选择会使训练交叉验证分数偏乐观；测试结果才用于独立检查，也不足以证明某个模型在所有数据上都最优。这里复现的是历史标签分类，CSV 没有预测时间窗口，不能据此声称已经验证了未来若干个月的离职预测能力。
'''
    run.finish('复现实验结果', body)

if __name__ == '__main__':
    main()
