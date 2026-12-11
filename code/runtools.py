"""Helpers shared by reproduce_all.py and spot_check.py: running one experiment command.

The experiment scripts (exp*.py) take one JSON argument, append their rows to the output file named
in it, and skip every case that is already in that file. Some of the published runs were stopped
before they finished all cases of their command. To re-run exactly the published cases with the
unchanged scripts, `run_script` first writes placeholder rows for the cases that are to be skipped,
runs the script, and then deletes the placeholders again.

exp3_fpc.py prints a summary over all rows of its output file after its last case. The placeholder
rows lack the fields of that summary, so the summary step fails and the script ends with an error
after it has computed and saved every case. A run with placeholders therefore counts as successful
when every case in `expect` is in the output file; the log then says so.
"""
import json, os, subprocess, sys, time

CODE = os.path.dirname(os.path.abspath(__file__))


def _rows(path):
    return json.load(open(path)) if os.path.exists(path) else []


def run_script(script, cfg, cwd, log=None, skip=(), keys=(), expect=None):
    """Runs code/<script> with the JSON argument cfg in the folder cwd and returns 0 on success.
    skip:   cases (tuples of the values of `keys`) that the script must not compute;
    expect: cases that must be in the output file after the run (checked when given)."""
    out = os.path.join(cwd, cfg['out'])
    if skip:
        rows = [r for r in _rows(out) if not r.get('_placeholder')]
        done = {tuple(r[k] for k in keys) for r in rows}
        rows += [dict(zip(keys, c), _placeholder=True) for c in skip if tuple(c) not in done]
        json.dump(rows, open(out, 'w'))
    cmd = [sys.executable, os.path.join(CODE, script), json.dumps(cfg)]
    t0 = time.time()
    with open(log, 'a') if log else open(os.devnull, 'w') as fh:
        fh.write(f'\n$ python code/{script} \'{json.dumps(cfg)}\'\n')
        fh.flush()
        code = subprocess.call(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT)
        rows = [r for r in _rows(out) if not r.get('_placeholder')]
        if skip:
            json.dump(rows, open(out, 'w'))
        if expect is not None:
            have = {tuple(r[k] for k in keys) for r in rows}
            missing = [c for c in expect if tuple(c) not in have]
            if missing:
                fh.write(f'# {len(missing)} expected case(s) missing, for example {missing[0]}\n')
                code = code or 1
            elif code:
                fh.write('# every expected case was computed and saved; the error above comes from the summary\n'
                         '# step at the end of the script, which also reads the placeholder rows\n')
                code = 0
        fh.write(f'# exit code {code}, {time.time() - t0:.0f} s\n')
    return code
