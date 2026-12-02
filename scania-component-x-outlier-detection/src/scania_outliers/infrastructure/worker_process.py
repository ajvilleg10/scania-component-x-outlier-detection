"""Stream preparation logs and classify explicitly reported memory exhaustion.
Unknown failures propagate; no broad retry of corrupted or incompatible artifacts.
"""
from collections import deque
import subprocess


class PreparationMemoryError(MemoryError):
    """Worker reported genuine JVM/host memory exhaustion."""


def run_preparation_worker(command):
    tail=deque(maxlen=40)
    memory_error=False
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors='replace', bufsize=1) as proc:
        try:
            for line in proc.stdout:
                print(line, end='', flush=True)
                tail.append(line)
                if any(token in line for token in ('java.lang.OutOfMemoryError', 'Java heap space', 'GC overhead limit exceeded', 'SparkOutOfMemoryError', 'Cannot allocate memory')):
                    memory_error=True
            status=proc.wait()
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill(); proc.wait()
            raise
    if status:
        if memory_error:
            raise PreparationMemoryError('Spark preparation reported memory exhaustion; incomplete cache not accepted')
        raise subprocess.CalledProcessError(status,command,output=''.join(tail))
