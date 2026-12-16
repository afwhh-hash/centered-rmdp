"""Response of the centered conic and saddle formulations to reward shifts."""
import subprocess
import sys
from .common import CONFIG, read, save


def run(out, workers, calibrate, smoke, replay=False):
    def launch(module, path, *args):
        subprocess.run([sys.executable, '-m', 'value_spread.'+module, '--out', path,
                        '--workers', str(workers), *args], check=True)

    steps = CONFIG/'value_spread.json'
    if calibrate:
        launch('calibrate_mixed', out/'scalar')
        launch('calibrate_relative', out/'diagonal', '--scalar-steps', out/'scalar/frozen_steps.json')
        options = read(out/'diagonal/frozen_steps.json')
        # The retry policy and 130-call stall windows were fixed after development.
        for value in options.values():
            value['warm']['stall_window_queries'] = 130
        steps = out/'selected.json'
        save(steps, options)
    launch('mixed', out, '--steps', steps, *(['--replay'] if replay else []), *(['--smoke'] if smoke else []))
