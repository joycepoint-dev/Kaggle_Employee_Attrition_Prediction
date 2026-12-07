"""各模型目录的本地训练实现。调参使用原始训练折，最终拟合使用本地处理结果 CSV。"""
import argparse
import time
import json
import joblib
from joblib import parallel_backend
from threadpoolctl import threadpool_limits
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, classification_report, make_scorer)
from sklearn.pipeline import Pipeline as InferencePipeline
from imblearn.pipeline import Pipeline
from common import (LocalRun, SEED, ROW_ID, TARGET, SAMPLING_LABELS, xy, preprocessor_for,
                    sampler_for, assert_disjoint, markdown_table, pd, np, plt, sns)

SCORING = {'accuracy': 'accuracy', 'precision': make_scorer(precision_score, zero_division=0),
           'recall': 'recall', 'f1': 'f1', 'roc_auc': 'roc_auc', 'average_precision': 'average_precision'}
CV_FOLDS = 5


def metrics(y, pred, proba):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'accuracy': accuracy_score(y, pred), 'precision': precision_score(y, pred, zero_division=0),
            'recall': recall_score(y, pred), 'f1': f1_score(y, pred), 'roc_auc': roc_auc_score(y, proba),
            'average_precision': average_precision_score(y, proba),
            'balanced_accuracy': balanced_accuracy_score(y, pred),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}


def configurations(family, scope):
    """所有参数范围显式记录。full 保留原文范围，auto 改为等价 sqrt 并去重。"""
    if family == 'logistic':
        estimator = LogisticRegression(penalty='l1', solver='liblinear', max_iter=3000, random_state=SEED, n_jobs=1)
        return [('tuned', estimator, {'C': [0.01, 0.1, 1, 10, 100]}, 'recall', False, None)]
    if family == 'tree':
        estimator = DecisionTreeClassifier(random_state=SEED)
        params = {'criterion': ['gini', 'entropy'], 'splitter': ['best', 'random'],
                  'max_depth': list(range(1, 20)) if scope == 'full' else [3, 5, 7, None],
                  'min_samples_split': [2, 3, 4] if scope == 'full' else [2, 5],
                  'min_samples_leaf': list(range(1, 20)) if scope == 'full' else [1, 4]}
        return [('default', estimator, {}, 'accuracy', False, None),
                ('grid', estimator, params, 'accuracy', False, None)]
    estimator = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)
    if family == 'forest_default':
        return [('default', estimator, {}, 'f1', False, None)]
    if family == 'forest_grid':
        params = {'n_estimators': [100, 500, 1000, 1500] if scope == 'full' else [100, 300],
                  'max_features': ['sqrt'], 'max_depth': [2, 3, 5, None] if scope == 'full' else [7, None],
                  'min_samples_split': [2, 5, 10] if scope == 'full' else [2],
                  'min_samples_leaf': [1, 2, 4, 10] if scope == 'full' else [1, 4],
                  'bootstrap': [True, False] if scope == 'full' else [True]}
        reference = {'n_estimators': 1500, 'min_samples_leaf': 2, 'min_samples_split': 5,
                     'max_features': 'sqrt', 'max_depth': None, 'bootstrap': True}
        return [('grid', estimator, params, 'f1', False, None),
                ('article_params', clone(estimator).set_params(**reference), {}, 'f1', False, ['under'])]
    if family == 'forest_random':
        params = {'n_estimators': [100, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000] if scope == 'full' else [100, 200, 400, 800],
                  'max_features': ['sqrt'],
                  'max_depth': list(range(10, 111, 10)) + [None] if scope == 'full' else [5, 10, 20, None],
                  'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4],
                  'bootstrap': [True, False]}
        reference = {'n_estimators': 1800, 'min_samples_leaf': 2, 'min_samples_split': 2,
                     'max_features': 'sqrt', 'max_depth': 110, 'bootstrap': True}
        return [('random', estimator, params, 'f1', True, None),
                ('article_params', clone(estimator).set_params(**reference), {}, 'f1', False, ['under'])]
    raise ValueError(family)


def main(script, family):
    parser = argparse.ArgumentParser(description='只读取本目录数据。standard 完成全部流程；full 使用原文大范围调参。')
    parser.add_argument('--search', choices=['standard', 'full'], default='standard')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs 必须至少为 1')
    run = LocalRun(script)
    raw_train = run.read('train_clean.csv')
    raw_test = run.read('test_clean.csv')
    test = run.read('test_encoded.csv')
    train_sets = {kind: run.read(f'train_{kind}.csv') for kind in SAMPLING_LABELS}
    prep = joblib.load(run.input('preprocessor.joblib'))
    raw_x, raw_y = xy(raw_train)
    test_x, test_y = xy(test)
    assert_disjoint(raw_train, raw_test)
    assert raw_train[ROW_ID].is_unique
    pd.testing.assert_series_equal(test[ROW_ID], raw_test[ROW_ID])
    pd.testing.assert_series_equal(test[TARGET], raw_test[TARGET])
    # 确保模型真正使用上游提供的变换结果，且与变换器一致。
    original_x, _ = xy(train_sets['original'])
    pd.testing.assert_series_equal(train_sets['original'][ROW_ID], raw_train[ROW_ID])
    pd.testing.assert_series_equal(train_sets['original'][TARGET], raw_train[TARGET])
    np.testing.assert_allclose(prep.transform(raw_x), original_x, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(prep.transform(xy(raw_test)[0]), test_x, rtol=1e-10, atol=1e-12)
    for kind, train in train_sets.items():
        assert_disjoint(train, test)
        assert set(train[ROW_ID]).issubset(set(raw_train[ROW_ID]))
        assert xy(train)[0].columns.tolist() == test_x.columns.tolist()
        # 复核采样数据的每行确实来源于本地原始训练集，标签与数值都没有错位。
        expected = train_sets['original'].set_index(ROW_ID).loc[train[ROW_ID]].reset_index()
        pd.testing.assert_frame_equal(train.reset_index(drop=True), expected, check_exact=False, rtol=1e-10, atol=1e-12)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    folds = []
    for fold, (tr, va) in enumerate(cv.split(raw_x, raw_y), start=1):
        assert not set(raw_train.iloc[tr][ROW_ID]) & set(raw_train.iloc[va][ROW_ID])
        folds.extend({'fold': fold, ROW_ID: int(raw_train.iloc[i][ROW_ID]), 'role': role}
                     for role, positions in [('train', tr), ('validation', va)] for i in positions)
    run.csv(pd.DataFrame(folds), 'tables/cv_fold_assignments.csv')
    results, predictions, searches = [], [], []
    step_id = {'logistic': '08', 'tree': '09', 'forest_default': '10',
               'forest_grid': '11', 'forest_random': '12'}[family]

    for variant, estimator, params, refit, randomized, allowed in configurations(family, args.search):
        for kind, train in train_sets.items():
            if allowed is not None and kind not in allowed:
                continue
            model_id = f'{step_id}_{variant}_{kind}'
            print(f'{model_id}: 开始 {CV_FOLDS} 折训练集交叉验证', flush=True)
            pipe = Pipeline([('preprocess', preprocessor_for(raw_x)), ('sample', sampler_for(kind)), ('model', clone(estimator))])
            prefixed = {'model__' + k: v for k, v in params.items()}
            # liblinear 的底层随机数状态不适合并发线程拟合；串行搜索保证相同种子可复现。
            search_jobs = 1 if family == 'logistic' else args.jobs
            kwargs = dict(estimator=pipe, scoring=SCORING, refit=False, cv=cv, n_jobs=search_jobs,
                          error_score='raise', return_train_score=False)
            if randomized:
                search = RandomizedSearchCV(param_distributions=prefixed,
                                            n_iter=100 if args.search == 'full' else 16,
                                            random_state=SEED, **kwargs)
            else:
                search = GridSearchCV(param_grid=prefixed, **kwargs)
            start = time.perf_counter()
            # 使用线程并行，避免在 Windows 中启动大量子进程及嵌套并行。
            with parallel_backend('threading'), threadpool_limits(limits=1):
                search.fit(raw_x, raw_y)
            elapsed = time.perf_counter() - start
            scores = pd.DataFrame(search.cv_results_)
            idx = int(scores[f'mean_test_{refit}'].idxmax())
            selected_params = {k.removeprefix('model__'): v for k, v in search.cv_results_['params'][idx].items()}
            run.csv(scores, f'tables/{model_id}_cv_results.csv')
            # 最终拟合明确读取已经复制到本目录的原始/欠采样/过采样 CSV。
            fit_x, fit_y = xy(train)
            model = clone(estimator).set_params(**selected_params)
            with threadpool_limits(limits=1):
                model.fit(fit_x, fit_y)
            proba = model.predict_proba(test_x)[:, 1]
            pred = model.predict(test_x)
            row = {'model_id': model_id, 'family': family, 'variant': variant, 'sampling': kind,
                   'train_rows': len(train), 'unique_train_employees': train[ROW_ID].nunique(),
                   'test_rows': len(test), 'cv_folds': CV_FOLDS, 'search_scope': args.search,
                   'cv_selection_metric': refit, 'cv_selection_score': scores.loc[idx, f'mean_test_{refit}'],
                   'cv_average_precision': scores.loc[idx, 'mean_test_average_precision'],
                   'cv_ap_std': scores.loc[idx, 'std_test_average_precision'],
                   'cv_f1': scores.loc[idx, 'mean_test_f1'], 'cv_recall': scores.loc[idx, 'mean_test_recall'],
                   'cv_seconds': elapsed, 'train_accuracy': accuracy_score(fit_y, model.predict(fit_x)),
                   **metrics(test_y, pred, proba)}
            results.append(row)
            predictions.append(pd.DataFrame({'model_id': model_id, ROW_ID: test[ROW_ID], 'y_true': test_y,
                                              'y_pred': pred, 'probability': proba}))
            run.csv(pd.DataFrame(classification_report(test_y, pred, output_dict=True, zero_division=0)).T.reset_index(names='label'),
                    f'tables/{model_id}_classification_report.csv')
            searches.append({'model_id': model_id, 'search_scope': args.search, 'candidate_count': len(scores),
                             'fit_count': len(scores) * CV_FOLDS, 'selection_metric': refit,
                             'search_space': params, 'selected_model_parameters': model.get_params()})
            # 保存的是已拟合的标准 sklearn Pipeline，可直接接受清洗后的原始特征。
            inference = InferencePipeline([('preprocess', prep), ('model', model)])
            model_path = run.output(f'models/{model_id}.joblib')
            joblib.dump(inference, model_path, compress=3)
            # 有意义的落盘验证：重新加载模型，预测须与已导出的 CSV 一致。
            loaded = joblib.load(model_path)
            np.testing.assert_allclose(loaded.predict_proba(xy(raw_test)[0])[:, 1], proba, rtol=1e-9, atol=1e-10)
            plt.figure(figsize=(5.5, 4.6))
            sns.heatmap(confusion_matrix(test_y, pred, labels=[0, 1]), annot=True, fmt='d', cmap='Blues', cbar=False,
                        xticklabels=['未离职 0', '已离职 1'], yticklabels=['未离职 0', '已离职 1'])
            plt.xlabel('预测类别'); plt.ylabel('真实类别')
            plt.title(f'{model_id}\n召回率 {row["recall"]:.1%} / 精确率 {row["precision"]:.1%}')
            run.figure(f'{model_id}_confusion_matrix.png')
            importance = model.coef_[0] if hasattr(model, 'coef_') else model.feature_importances_
            features = pd.DataFrame({'feature': fit_x.columns, 'importance': importance, 'absolute_importance': np.abs(importance)})
            features = features.sort_values('absolute_importance', ascending=False)
            run.csv(features, f'tables/{model_id}_feature_importance.csv')
            plt.figure(figsize=(8, 6))
            top = features.head(15).iloc[::-1]
            plt.barh(top.feature, top.importance, color='#4776a8')
            plt.title(model_id + ('：逻辑回归系数' if hasattr(model, 'coef_') else '：特征重要性'))
            plt.xlabel('系数（带方向）' if hasattr(model, 'coef_') else '不纯度重要性')
            run.figure(f'{model_id}_feature_importance.png')
            print(f'{model_id}: AP={row["average_precision"]:.4f}, ROC-AUC={row["roc_auc"]:.4f}, recall={row["recall"]:.4f}', flush=True)
            # 每个模型完成即持久化；长搜索被中断时仍可检查已完成结果。
            run.csv(pd.DataFrame(results), 'metrics.csv')
            run.csv(pd.concat(predictions, ignore_index=True), 'predictions.csv')
            run.json(searches, 'search_config.json')

    table = pd.DataFrame(results)[['model_id', 'cv_average_precision', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'average_precision']]
    titles = {'logistic': '逻辑回归', 'tree': '决策树', 'forest_default': '随机森林默认参数',
              'forest_grid': '随机森林网格搜索', 'forest_random': '随机森林随机搜索'}
    run.finish(titles[family], f'本次搜索模式：`{args.search}`。所有配置使用同一份 {len(test)} 人测试集；离职类别为正类，分类使用模型默认决策规则（概率分界约为 0.5），不在测试集上调阈值。\n\n{markdown_table(table)}\n\n调参只使用 `train_clean.csv`，每个训练折内重新拟合预处理和采样；选定参数后用本目录的 `train_original.csv` / `train_under.csv` / `train_over.csv` 进行最终训练。测试集仅评估，不参与参数选择。\n\n逻辑回归按召回率、决策树按准确率、随机森林按 F1 选参数，延续原文标准。各方法统一使用相同的五折分层划分。完整参数范围与候选结果见 `search_config.json` 和 `tables/*_cv_results.csv`。`article_params` 表示直接使用原文给出的参数，仍使用修正后的无重叠数据流程。\n\n`models/` 是可重新加载的模型；`predictions.csv` 包含每名测试员工的预测，`plots/` 包含混淆矩阵和特征重要性。特征重要性不代表因果关系。')
