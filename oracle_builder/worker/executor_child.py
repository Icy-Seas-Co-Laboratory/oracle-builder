"""Fixed subprocess entrypoint; accepts only parent-created local requests."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import traceback

from oracle_builder.storage_capacity import STORAGE_EXHAUSTED_EXIT, is_storage_exhausted

EVENT_PREFIX = 'ORACLE_WORKER_EVENT='
RESULT_MARKER = 'ORACLE_WORKER_RESULT_READY'


def execute_request(request_path, executor):
    request = json.loads(Path(request_path).read_text())

    def emit(event, message, data=None):
        print(EVENT_PREFIX + json.dumps({'event': event, 'message': message, 'data': data or {}}, allow_nan=False), flush=True)

    # This control path is generated locally and never comes from a WorkUnit.
    executor.control_file = request.get('control_file')
    try:
        result = executor.execute(work_unit=request['work_unit'], inputs={key: Path(value) for key,value in request['inputs'].items()},
            configuration=Path(request['configuration']) if request.get('configuration') else None,
            staging=Path(request['staging']), emit_event=emit)
    except Exception as exc:
        if is_storage_exhausted(exc):
            print(str(exc), file=sys.stderr, flush=True)
            raise SystemExit(STORAGE_EXHAUSTED_EXIT) from exc
        Path(request['result_path']).write_text(json.dumps({'execution_error': {
            'type': type(exc).__name__, 'message': str(exc)[:1200],
            'traceback': ''.join(traceback.format_tb(exc.__traceback__))[-6000:],
        }}, allow_nan=False))
        raise
    Path(request['result_path']).write_text(json.dumps(result or {}, allow_nan=False))


def main():
    from oracle_builder.worker.pull import TrainingExecutor, InferenceExecutor, DeterministicPackagingExecutor

    if sys.argv[1] == "--resident-inference":
        executor = InferenceExecutor(reuse_model=True)
        for line in sys.stdin:
            execute_request(json.loads(line), executor)
            print("\n" + RESULT_MARKER, flush=True)
        return

    request_path = Path(sys.argv[1])
    action = json.loads(request_path.read_text())["work_unit"]["action"]
    executors = {'train': TrainingExecutor, 'infer': InferenceExecutor, 'package': DeterministicPackagingExecutor}
    execute_request(request_path, executors[action]())


if __name__ == '__main__':
    main()
