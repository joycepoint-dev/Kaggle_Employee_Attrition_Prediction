"""总入口只负责复制输入/支持代码、调用步骤和记录运行情况。业务脚本均从本地读数据。"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / '00_运行配置'
STEPS = {
    1: '01_数据检查', 2: '02_数据清洗', 3: '03_训练测试划分', 4: '04_探索性分析',
    5: '05_归一化与编码', 6: '06_欠采样', 7: '07_过采样', 8: '08_逻辑回归',
    9: '09_决策树', 10: '10_随机森林默认参数', 11: '11_随机森林网格搜索',
    12: '12_随机森林随机搜索', 13: '13_模型评估与比较'}


def dependencies(step):
    if step == 1: return []
    if step == 2: return [(1, 'raw.csv', 'raw.csv')]
    if step == 3: return [(2, 'cleaned.csv', 'cleaned.csv')]
    if step == 4: return [(3, 'train_clean.csv', 'train_clean.csv')]
    if step == 5: return [(3, name, name) for name in ['train_clean.csv', 'test_clean.csv']]
    if step in [6, 7]: return [(5, name, name) for name in ['train_encoded.csv', 'test_encoded.csv']]
    if step in range(8, 13):
        return [(3, 'train_clean.csv', 'train_clean.csv'), (3, 'test_clean.csv', 'test_clean.csv'),
                (5, 'train_encoded.csv', 'train_original.csv'), (5, 'test_encoded.csv', 'test_encoded.csv'),
                (6, 'train_under.csv', 'train_under.csv'), (7, 'train_over.csv', 'train_over.csv'),
                (5, 'preprocessor.joblib', 'preprocessor.joblib')]
    return [(5, 'train_encoded.csv', 'train_original.csv'), (5, 'test_encoded.csv', 'test_encoded.csv')] + [
        (source, filename, f'input_{source:02d}_{filename}') for source in range(8, 13) for filename in ['metrics.csv', 'predictions.csv']]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_checked(source, dest):
    if not source.is_file():
        raise FileNotFoundError(f'缺少上游结果，请先运行对应步骤: {source}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
    source_hash = digest(source)
    if digest(dest) != source_hash:
        raise RuntimeError(f'复制校验失败: {dest}')
    return {'source': str(source.relative_to(ROOT)), 'destination': str(dest.relative_to(ROOT)), 'sha256': source_hash}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-step', type=int, default=1, choices=range(1, 14))
    parser.add_argument('--to-step', type=int, default=13, choices=range(1, 14))
    parser.add_argument('--search', default='standard', choices=['standard', 'full'])
    parser.add_argument('--jobs', default=4, type=int)
    args = parser.parse_args()
    if args.from_step > args.to_step: parser.error('起始步骤不能大于结束步骤')
    if args.jobs < 1: parser.error('--jobs 必须至少为 1')
    logs = CONFIG / 'logs'; logs.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    execution = []
    for step in range(args.from_step, args.to_step + 1):
        folder = ROOT / STEPS[step]
        copy_checked(CONFIG / 'common.py', folder / 'common.py')
        copy_checked(CONFIG / 'requirements.txt', folder / 'requirements.txt')
        if step >= 8:
            copy_checked(CONFIG / 'model_common.py', folder / 'model_common.py')
        copies = [copy_checked(ROOT / STEPS[source] / source_name, folder / target_name)
                  for source, source_name, target_name in dependencies(step)]
        (folder / 'input_sources.json').write_text(json.dumps(copies, ensure_ascii=False, indent=2), encoding='utf-8')
        cmd = [sys.executable, '-u', str(folder / 'run.py')]
        if step in range(8, 13): cmd.extend(['--search', args.search, '--jobs', str(args.jobs)])
        print(f'\n[{step:02d}/13] {STEPS[step]}', flush=True)
        start = time.perf_counter()
        with (logs / f'{step:02d}.log').open('w', encoding='utf-8') as log:
            proc = subprocess.Popen(cmd, cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding='utf-8', errors='replace')
            for line in proc.stdout:
                print(line, end='', flush=True); log.write(line); log.flush()
            code = proc.wait()
        execution.append({'step': step, 'name': STEPS[step], 'seconds': time.perf_counter() - start, 'exit_code': code})
        (CONFIG / 'latest_execution.json').write_text(json.dumps(execution, ensure_ascii=False, indent=2), encoding='utf-8')
        if code:
            raise SystemExit(f'{STEPS[step]} 执行失败，详情见 00_运行配置/logs/{step:02d}.log')
        # 确认步骤声明读取的所有输入均是刚复制的同名副本，且未修改输入。
        manifest = json.loads((folder / 'run_manifest.json').read_text(encoding='utf-8'))
        for item in copies:
            name = Path(item['destination']).name
            if manifest['inputs'][name]['sha256'] != item['sha256']:
                raise AssertionError(f'步骤输入与复制记录不一致: {name}')
            if digest(folder / name) != item['sha256']:
                raise AssertionError(f'步骤修改了输入副本: {name}')
    print('\n指定步骤全部完成。最终结果见 13_模型评估与比较/结果说明.md。', flush=True)

if __name__ == '__main__':
    main()
