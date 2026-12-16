"""Keep native build products and scratch files in a private run directory."""
import os
import platform
from importlib.metadata import version
from pathlib import Path
import shutil
import subprocess
import sys
from .common import ROOT, CONFIG, read, save, write


def mac_sdk(env, out):
    """Check that the selected compiler can link against the active SDK."""
    if sys.platform != 'darwin' or 'SDKROOT' in env:
        return
    root = Path('/Library/Developer/CommandLineTools/SDKs')
    for sdk in [None, *sorted(root.glob('MacOSX[0-9]*.sdk'), reverse=True)]:
        probe = out/'probe.so'
        options = dict(env) if sdk is None else dict(env, SDKROOT=str(sdk))
        result = subprocess.run([env.get('CXX','c++'),'-std=c++17','-dynamiclib','-x','c++','-','-o',probe],
                                input='#include <vector>\nstd::vector<int> v;', text=True,
                                capture_output=True, env=options)
        probe.unlink(missing_ok=True)
        if result.returncode==0:
            if sdk:
                env['SDKROOT']=str(sdk)
                print('Using compatible SDK',sdk.name,flush=True)
            return
    raise RuntimeError(result.stderr)


def run(out, workers, calibrate, smoke):
    env = dict(os.environ, BENCH_WORKERS=str(workers), BENCH_SMOKE=str(int(smoke)))
    mac_sdk(env,out)
    compiler = subprocess.check_output([env.get('CXX','c++'), '--version'], env=env, text=True)
    cpu = platform.processor() or platform.machine()
    if sys.platform == 'darwin' and shutil.which('sysctl'):
        info = subprocess.run(['sysctl','-n','machdep.cpu.brand_string'], text=True, capture_output=True)
        if info.returncode == 0:
            cpu = info.stdout.strip() or cpu
    elif Path('/proc/cpuinfo').exists():
        cpu = next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name') and ':' in line), cpu)
    seeds = 1 if smoke else 30
    save(out/'environment.json', dict(
        system=platform.system(), release=platform.release(), machine=platform.machine(),
        processor=cpu, logical_cpus=os.cpu_count(), python=platform.python_version(),
        compiler=compiler.splitlines()[0], sdk=Path(env.get('SDKROOT','')).name,
        requested_workers=workers, timed_workers=max(i for i in range(1,min(workers,6)+1) if seeds%i==0),
        numerical_threads=1, packages={key:version(key) for key in
            ('numpy','scipy','clarabel','threadpoolctl','matplotlib')}))
    for f in (ROOT/'src/timing').iterdir():
        if f.suffix in ('.py', '.cpp'):
            shutil.copyfile(f, out/f.name)

    def launch(script):
        subprocess.run([sys.executable, script+'.py'], cwd=out, env=env, check=True)

    if calibrate:
        for script in ('calibrate','refine','guard'):
            launch(script)
    else:
        shutil.copyfile(CONFIG/'timing.json', out/'frozen.json')
    for script in ('find_pd','find_cl'):
        launch(script)
    # Use separate timing sessions for the primal-dual and conic measurements.
    for session in ('pd','cl'):
        env['TIMING_SESSION'] = session
        launch('replay')
    (out/'timed').mkdir()
    files = sorted((out/'timed_pd').glob('*.json'))
    assert len(files) == (1 if smoke else 330)
    for f in files:
        pd = read(f)
        cl = read(out/'timed_cl'/f.name)
        assert pd['settings'] == cl['settings']
        assert pd['check_every_update'] and cl['check_every_update']
        assert {r['hash'] for r in pd['results']} == {r['hash'] for r in cl['results']}
        save(out/'timed'/f.name, dict(settings=pd['settings'], check_every_update=True,
            results=pd['results'] + cl['results'], pd_order=pd['order'], cl_order=cl['order']))
    if smoke:
        data = read(out/'timed/30_0.1_12601.json')['results']
        if len(data)!=3 or not all(r['ok'] for r in data):
            raise RuntimeError('Small timing instance was not certified by all methods')
        write(out/'Garnet_cases.csv',data)
    else:
        launch('summarize')
