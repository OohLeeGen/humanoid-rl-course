"""Show exactly one training run on the project's localhost TensorBoard port."""
from pathlib import Path
import argparse, fcntl, json, os, signal, subprocess, sys, time, urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import _project
from supermimic.paths import PROJECT_ROOT

def _arguments(pid):
    try:
        return Path(f'/proc/{pid}/cmdline').read_bytes().decode().strip('\0').split('\0')
    except (OSError, UnicodeError):
        return []

def _option(args, flag):
    for i, arg in enumerate(args):
        if arg == flag and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith(flag + '='):
            return arg.split('=', 1)[1]
    return None

def switch_tensorboard(root, run_id, port=6006):
    root=Path(root).resolve()
    if Path(run_id).name != run_id or run_id in ('.','..'):
        raise ValueError('run_id must be one directory name')
    run=root/'runs'/run_id
    if not (run/'provenance.json').is_file():
        raise FileNotFoundError(f'No training provenance: {run}')
    logdir=run/'tensorboard'; logdir.mkdir(exist_ok=True)
    reports=root/'reports'; reports.mkdir(exist_ok=True)
    with (reports/'.tensorboard-current.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        # Only stop TensorBoard services owned by this project and this port.
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():continue
            args=_arguments(proc.name)
            if not any(a == 'tensorboard.main' or Path(a).name == 'tensorboard' for a in args):continue
            oldlog=_option(args,'--logdir')
            if not oldlog or int(_option(args,'--port') or 6006) != port:continue
            if not Path(oldlog).resolve().is_relative_to(root/'runs'):continue
            pid=int(proc.name)
            os.kill(pid,signal.SIGTERM)
            deadline=time.monotonic()+10
            while _arguments(pid) and time.monotonic()<deadline:time.sleep(.1)
            if _arguments(pid):raise RuntimeError(f'Project TensorBoard PID {pid} did not exit')
        command=[sys.executable,'-m','tensorboard.main','--logdir',str(logdir),'--host','127.0.0.1','--port',str(port)]
        log=reports/'tensorboard_current.log'
        with log.open('a') as stream:
            child=subprocess.Popen(command,cwd=root,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        deadline=time.monotonic()+25
        while time.monotonic()<deadline:
            if child.poll() is not None:raise RuntimeError(f'TensorBoard failed: see {log}')
            try:
                with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f'http://127.0.0.1:{port}/data/logdir',timeout=1) as response:
                    actual=json.load(response)['logdir']
                if Path(actual).resolve()==logdir:break
            except (OSError,ValueError,KeyError):pass
            time.sleep(.25)
        else:
            child.terminate()
            raise RuntimeError(f'TensorBoard did not serve {logdir}: see {log}')
        record={'run_id':run_id,'pid':child.pid,'logdir':str(logdir),'url':f'http://127.0.0.1:{port}','updated_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
        for name in ('current_training.json','tensorboard_current.json'):
            target=reports/name;temp=target.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2)+'\n');os.replace(temp,target)
        print(json.dumps({'event':'tensorboard_current',**record}),flush=True)
        return record

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=PROJECT_ROOT)
    p.add_argument('--run-id', required=True)
    p.add_argument('--port', type=int, default=6006)
    a=p.parse_args();switch_tensorboard(a.root, a.run_id, a.port)
