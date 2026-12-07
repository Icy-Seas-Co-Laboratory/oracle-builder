#!/usr/bin/env python3
"""Smoke-test a staged desktop runtime from an empty directory."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import shutil

def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--python", required=True); args = parser.parse_args()
    python = Path(args.python).resolve()
    if not python.is_file(): raise SystemExit("--python must name the staged runtime interpreter")
    program = """import os,sys,tempfile
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']='-1'; os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np, tensorflow as tf, oracle_builder
from pathlib import Path
from oracle_builder.orchestration.service import Orchestrator
tf.config.set_visible_devices([], 'GPU')
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.keras.utils.set_random_seed(42)
model=tf.keras.Sequential([tf.keras.layers.Input((1,)),tf.keras.layers.Dense(1)])
model.compile(optimizer=tf.keras.optimizers.SGD(0.05),loss='mse')
x=np.array([[0.],[1.],[2.],[3.]],dtype='float32'); y=2*x+1
losses=[float(model.train_on_batch(x,y)) for _ in range(30)]
prediction=model(x,training=False).numpy()
assert prediction.shape==(4,1) and np.isfinite(prediction).all()
assert np.isfinite(losses).all() and losses[-1]<losses[0]
with tempfile.TemporaryDirectory(prefix='oracle-packaged-assets-') as directory:
    workspace=Path(directory)/'workspace'; workspace.mkdir()
    orchestrator=Orchestrator(Path(directory)/'orchestrator.sqlite', workspace_root=workspace)
    templates=orchestrator.model_definition_templates()
    assert templates and any(item['template_id']=='resnet18' for item in templates)
    assert orchestrator.configuration_schema()['fields']
    assert orchestrator.model_setup('resnet18')['config']['architecture']['version']==2
    assert orchestrator.model_setup('unet')['config']['architecture']['version']==2
print(oracle_builder.__file__)
print(f'Packaged templates: {len(templates)}',flush=True)
print(f'CPU TensorFlow {tf.__version__}: loss {losses[0]:.6f} -> {losses[-1]:.6f}',flush=True)
"""
    environment = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "VIRTUAL_ENV"}}
    environment.update({"PYTHONNOUSERSITE":"1", "PYTHONDONTWRITEBYTECODE":"1", "CUDA_VISIBLE_DEVICES":"-1"})
    with tempfile.TemporaryDirectory(prefix="oracle-packaged-runtime-") as directory:
        environment.update({'KERAS_HOME': str(Path(directory)/'keras'), 'MPLCONFIGDIR': str(Path(directory)/'matplotlib')})
        subprocess.run([str(python), "-I", "-c", program], cwd=directory, env=environment, check=True)
    # Test tooling belongs in a separate temporary target, never the staged
    # runtime. Run the copied tests with isolated Python and an explicit path.
    source_test = Path(__file__).resolve().parents[1] / "tests" / "test_desktop_runtime.py"
    with tempfile.TemporaryDirectory(prefix="oracle-packaged-runtime-tests-") as directory:
        root = Path(directory); tooling = root / "tooling"; test = root / source_test.name
        shutil.copy2(source_test, test)
        subprocess.run(["uv", "pip", "install", "--target", str(tooling), "pytest>=8,<9"], check=True, env=environment)
        runner = "import sys; sys.dont_write_bytecode=True; sys.path.insert(0, sys.argv[1]); import pytest; raise SystemExit(pytest.main([sys.argv[2], '-q']))"
        subprocess.run([str(python), "-I", "-c", runner, str(tooling), str(test)], cwd=root, env=environment, check=True)

if __name__ == "__main__": main()
