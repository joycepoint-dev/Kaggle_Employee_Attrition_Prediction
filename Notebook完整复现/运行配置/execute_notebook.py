"""用当前 Python 从空白内核执行整个 Notebook，并保留真实输出。"""
from pathlib import Path
import asyncio
import json
import os
import sys
import time
import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager


def main():
    config = Path(__file__).resolve().parent
    root = config.parent
    notebook_path = root / '员工离职预测_完整复现.ipynb'
    # 只在当前目录创建临时内核配置，不安装或修改全局 Jupyter 内核。
    kernels = config / 'kernels'
    kernel_dir = kernels / 'hr-local'
    kernel_dir.mkdir(parents=True, exist_ok=True)
    spec = {'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
            'display_name': 'HR local execution', 'language': 'python'}
    (kernel_dir / 'kernel.json').write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding='utf-8')
    manager = AsyncKernelManager(kernel_name='hr-local', kernel_spec_manager=KernelSpecManager(
        kernel_dirs=[str(kernels)], ensure_native_kernel=False))
    notebook = nbformat.read(notebook_path, as_version=4)
    # 每次重跑从清空输出、全新内核开始，验证没有依赖旧变量。
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    started = time.perf_counter()
    code_count = sum(cell.cell_type == 'code' for cell in notebook.cells)
    completed = []
    cell_started = {}

    def before_cell(cell, cell_index, **kwargs):
        if cell.cell_type == 'code':
            cell_started[cell_index] = time.perf_counter()
            print(f'开始代码单元格 {len(completed) + 1}/{code_count}：{cell.source.splitlines()[0]}', flush=True)

    def after_cell(cell, cell_index, **kwargs):
        if cell.cell_type == 'code':
            completed.append({'cell_index': cell_index, 'execution_count': cell.execution_count,
                              'seconds': time.perf_counter() - cell_started[cell_index]})
            # 增量保存：长时间训练过程中也可以打开 Notebook 查看已完成输出。
            nbformat.write(notebook, notebook_path)
            streams = ''.join(output.get('text', '') for output in cell.outputs if output.output_type == 'stream')
            if streams:
                print(streams[-1300:], flush=True)
            print(f'完成代码单元格 {len(completed)}/{code_count}', flush=True)

    client = NotebookClient(notebook, km=manager, timeout=7200, startup_timeout=60,
        resources={'metadata': {'path': str(root)}}, allow_errors=False, store_widget_state=False,
        on_cell_start=before_cell, on_cell_executed=after_cell)
    environment = os.environ.copy()
    environment.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1',
        IPYTHONDIR=str(config / 'ipython'), JUPYTER_CONFIG_DIR=str(config / 'jupyter'),
        JUPYTER_RUNTIME_DIR=str(config / 'runtime'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    for name in ['ipython', 'jupyter', 'runtime']:
        (config / name).mkdir(exist_ok=True)
    succeeded = False
    try:
        client.execute(cwd=str(root), env=environment, cleanup_kc=True)
        succeeded = True
    finally:
        nbformat.write(notebook, notebook_path)
        audit = {'success': succeeded, 'code_cells': code_count, 'completed_code_cells': len(completed),
                 'seconds': time.perf_counter() - started, 'python_executable': sys.executable, 'cells': completed}
        (config / 'execution_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    assert all(cell.execution_count is not None for cell in notebook.cells if cell.cell_type == 'code')
    assert not any(output.output_type == 'error' for cell in notebook.cells if cell.cell_type == 'code' for output in cell.outputs)
    print(f'全部 {code_count} 个代码单元格执行成功，用时 {time.perf_counter() - started:.1f} 秒。', flush=True)


if __name__ == '__main__':
    # Windows 的 Jupyter 通信使用 Selector 循环。
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    main()
