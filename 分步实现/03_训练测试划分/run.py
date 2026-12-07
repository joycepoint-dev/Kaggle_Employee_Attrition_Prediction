"""先固定测试集，再进行探索、学习变换和采样。"""
from sklearn.model_selection import train_test_split
from common import LocalRun, SEED, ROW_ID, class_counts, assert_disjoint, markdown_table, pd

def main():
    run = LocalRun(__file__)
    data = run.read('cleaned.csv')
    train, test = train_test_split(data, test_size=0.3, stratify=data.Attrition, random_state=SEED)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    assert_disjoint(train, test)
    assert set(train[ROW_ID]) | set(test[ROW_ID]) == set(data[ROW_ID])
    run.csv(train, 'train_clean.csv'); run.csv(test, 'test_clean.csv')
    counts = pd.concat([class_counts(train, '训练集'), class_counts(test, '测试集')])
    run.csv(counts, 'tables/split_counts.csv')
    run.json({'seed': SEED, 'test_size': 0.3, 'stratified': True, 'overlap': 0,
              'train_ids': train[ROW_ID].tolist(), 'test_ids': test[ROW_ID].tolist()}, 'split_audit.json')
    run.finish('训练集与测试集划分', f'固定随机种子 {SEED}，按离职标签分层，70% 用于训练、30% 用于测试。训练集 {len(train)} 人，测试集 {len(test)} 人，员工重叠为 0。\n\n{markdown_table(counts)}\n\n所有模型使用这一份固定测试集；不对测试集采样。')

if __name__ == '__main__':
    main()
