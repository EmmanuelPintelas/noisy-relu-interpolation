"""Re-runs the numerical experiments of the paper from scratch, stage by stage, and checks the result.

usage:
  python reproduce_all.py                    # all stages, into the folder rerun/
  python reproduce_all.py --list             # the stages and the commands they run
  python reproduce_all.py stiffness check    # selected stages, in the order given
  python reproduce_all.py --dest DIR ...     # another destination folder

The published raw outputs in results/ and the published figures and tables in outputs/ are never
modified. Each stage writes its raw outputs to DEST/results, the console output of its commands to
DEST/logs/<stage>.log, and the stage `figures` writes the figures and tables to DEST/outputs. The
stage `check` runs code/check_paper_numbers.py on DEST/results and DEST/outputs.

The commands reproduce exactly the cases of the published files. Some published runs were stopped
before they had finished all cases of their command; for these, cases that the published files do
not contain are skipped (see code/runtools.py). The pair-price script starts each ratio from the
solution at the previous ratio of the same sample, so its runs are repeated as they were made,
interruptions included. A stage that is interrupted now can be resumed by running it again, since
the experiment scripts skip the cases that are already in their output files (exp2, exp6 and exp7,
which are short, start again). For the pair price, a resumed run can then take a slightly different
path to the same optimum for the first ratio it solves (see README.md).
"""
import argparse, glob, json, os, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'code'))
from runtools import run_script

E3 = [-2, -1, 1, 2]
R8 = [1, 2, 4, 8, 16, 32, 64, 128]


def cases3(ns, seeds, fresh, es):      # the loop order of exp3_fpc.py
    return [(n, s, f, e) for n, S in zip(ns, seeds) for s in range(S) for f in range(fresh) for e in es]


def cases4(ns, seeds, rs):             # the loop order of exp4_jprice.py
    return [(n, s, r) for n, S in zip(ns, seeds) for s in range(S) for r in rs]


K3, K4 = ('n', 'seed', 'fresh', 'e'), ('n', 'seed', 'r')

# stage: (items of the paper, approximate time, [(script, config, cases to skip, key fields), ...])
STAGES = {
    'scaling': ('Figure 2, Tables SM1 and SM2, Sec. 6 and SM9; base solutions for all later stages', 'about 6 h', [
        ('exp1_scaling.py', {"d": 2, "n": [50, 100, 200, 400, 800], "seeds": [10, 10, 8, 6, 2], "out": "out1_d2.json"}, [], ()),
        ('exp1_scaling.py', {"d": 3, "n": [50, 100, 200, 400, 800], "seeds": [8, 8, 6, 4, 2], "out": "out1_d3.json"}, [], ()),
    ]),
    'pairs': ('Table SM3, Sec. SM9', 'about 1 h', [
        ('exp2_pairs.py', {"d": 2, "n": 200, "seeds": 4, "r": [1, 2, 4, 8, 16, 32, 64], "out": "out2_d2.json"}, [], ()),
        ('exp2_pairs.py', {"d": 3, "n": 200, "seeds": 3, "r": [1, 2, 4, 8, 16, 32, 64], "out": "out2_d3.json"}, [], ()),
    ]),
    'stiffness': ('Table SM4, Sec. 6 and SM9.1', 'about 3 h', [
        # d = 2: the run for n = 200 was stopped after 33 of its 64 cases, the run for n = 400 after 5 of 18
        ('exp3_fpc.py', {"d": 2, "n": [100, 200], "seeds": [4, 4], "fresh": 4, "e": E3, "out": "out3_d2.json"},
         cases3([100, 200], [4, 4], 4, E3)[64 + 33:], K3),
        ('exp3_fpc.py', {"d": 2, "n": [400], "seeds": [3], "fresh": 3, "e": [-2, 2], "out": "out3_d2.json"},
         cases3([400], [3], 3, [-2, 2])[5:], K3),
        ('exp3_fpc.py', {"d": 3, "n": [100, 200], "seeds": [4, 3], "fresh": 4, "e": E3, "out": "out3_d3.json"}, [], K3),
        ('exp3_fpc.py', {"d": 3, "n": [400], "seeds": [2], "fresh": 3, "e": [-2, 2], "out": "out3_d3.json"}, [], K3),
    ]),
    'price': ('Figure SM2, Sec. 6 and SM9.1', 'about 4 h', [
        # exp4_jprice.py warm-starts each ratio r from the solution at the previous ratio of the same sample
        # in the same run, so the commands below repeat the runs as they were made, interruptions included
        ('exp4_jprice.py', {"d": 2, "n": [100], "seeds": [4], "r": R8, "out": "out4_d2.json"}, [], K4),
        # d = 2, n = 200: the first run was stopped after r = 1 of the last sample; the resumed run solved
        # r = 2 (starting from the base solution), 4, 8 and 16 of that sample and was stopped during r = 32
        ('exp4_jprice.py', {"d": 2, "n": [200], "seeds": [3], "r": R8, "out": "out4_d2.json"}, [], K4),
        ('exp4_jprice.py', {"d": 2, "n": [200], "seeds": [4], "r": [1], "out": "out4_d2.json"}, [], K4),
        ('exp4_jprice.py', {"d": 2, "n": [200], "seeds": [4], "r": [2, 4, 8, 16], "out": "out4_d2.json"}, [], K4),
        ('exp4_jprice.py', {"d": 2, "n": [400], "seeds": [2], "r": [2, 4, 8, 16], "out": "out4_d2.json"}, [], K4),
        ('exp4_jprice.py', {"d": 2, "n": [800], "seeds": [1], "r": [4, 8, 16], "out": "out4_d2.json"}, [], K4),
        ('exp4_jprice.py', {"d": 3, "n": [100, 200], "seeds": [3, 3], "r": R8, "out": "out4_d3.json"}, [], K4),
        # d = 3, n = 400: the first run was stopped during r = 16 of the first sample; the second run solved
        # r = 16 of the first sample (starting from the base solution) and r = 4, 8, 16 of the second sample
        ('exp4_jprice.py', {"d": 3, "n": [400], "seeds": [1], "r": [1, 2, 4, 8], "out": "out4_d3.json"}, [], K4),
        ('exp4_jprice.py', {"d": 3, "n": [400], "seeds": [2], "r": [4, 8, 16], "out": "out4_d3.json"}, [], K4),
    ]),
    'path': ('Sec. SM9.1 and Remark SM8.9', 'about 15 min', [
        ('exp6_path.py', {"n": 100, "seed": 0, "fresh": 3, "emax": 3.0, "de": 0.1, "out": "out6_n100.json"}, [], ()),
    ]),
    'curvature': ('Sec. SM9.1 (sliding atoms)', 'about 5 min', [
        ('exp7_curv.py', {"n": 100, "seed": 0, "fresh": 3, "e": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1],
                          "out": "out7_n100.json"}, [], ()),
    ]),
    'active': ('Table SM5, Sec. SM8.5 and SM9.1', 'about 30 min', [
        ('exp8_active.py', {"d": 2, "n": [100, 200, 400, 800], "seeds": [3, 3, 2, 2], "out": "out8_d2.json"}, [], ()),
        ('exp8_active.py', {"d": 3, "n": [100, 200, 400], "seeds": [2, 2, 2], "out": "out8_d3.json"}, [], ()),
    ]),
    'figures': ('Figures 1, 2, SM1, SM2 and Tables SM1 to SM5', 'about 3 min', [
        'make_tables.py', 'make_new.py', 'make_phase.py', 'fig_pair.py']),
    'check': ('every number quoted in the paper', 'a few seconds', ['check_paper_numbers.py']),
}
NEEDS_SOL = {'stiffness', 'price', 'path', 'curvature', 'active'}

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('stages', nargs='*', help='stages to run (default: all, in order)')
ap.add_argument('--dest', default=os.path.join(ROOT, 'rerun'))
ap.add_argument('--list', action='store_true')
args = ap.parse_args()

if args.list:
    for name, (items, t, cmds) in STAGES.items():
        print(f'{name:10s} {items}  ({t})')
        for c in cmds:
            if isinstance(c, str):
                print(f'           python code/{c}')
            else:
                print(f'           python code/{c[0]} \'{json.dumps(c[1])}\'' + (f'   [skips {len(c[2])} cases]' if c[2] else ''))
    sys.exit(0)

stages = args.stages or list(STAGES)
for s in stages:
    if s not in STAGES:
        sys.exit(f'unknown stage {s!r}; known: {", ".join(STAGES)}')
dest = os.path.abspath(args.dest)
res, out, logs = (os.path.join(dest, x) for x in ('results', 'outputs', 'logs'))
for p in (res, out, logs, os.path.join(res, 'sol')):
    os.makedirs(p, exist_ok=True)
if os.path.samefile(res, os.path.join(ROOT, 'results')):
    sys.exit('the destination must not be the repository itself: the published results would be overwritten')

status = 0
for name in stages:
    items, t, cmds = STAGES[name]
    log = os.path.join(logs, name + '.log')
    print(f'== stage {name}: {items} ({t}); log: {log}', flush=True)
    t0 = time.time()
    if name in NEEDS_SOL and not glob.glob(os.path.join(res, 'sol', '*.npz')):
        print('   using the published base solutions results/sol/ (run the stage "scaling" first to recompute them)')
        for f in glob.glob(os.path.join(ROOT, 'results', 'sol', '*.npz')):
            shutil.copy(f, os.path.join(res, 'sol'))
    env = dict(os.environ, RESULTS_DIR=res, FIG_OUT=out)
    for c in cmds:
        if name == 'check':
            code = subprocess.call([sys.executable, os.path.join(ROOT, 'code', c), '--results', res, '--outputs', out])
        elif name == 'figures':
            with open(log, 'a') as fh:
                code = subprocess.call([sys.executable, os.path.join(ROOT, 'code', c)], env=env,
                                       stdout=fh, stderr=subprocess.STDOUT)
        else:
            script, cfg, skip, keys = c
            expect = None
            if skip:                   # the cases of the command that the published file contains
                expect = [x for x in cases3(cfg['n'], cfg['seeds'], cfg['fresh'], cfg['e']) if x not in skip]
            code = run_script(script, cfg, res, log, skip=skip, keys=keys, expect=expect)
        if code:
            print(f'   command {c if isinstance(c, str) else c[0]} ended with exit code {code}; see {log}')
            status = 1
    print(f'   finished in {(time.time() - t0) / 60:.1f} min', flush=True)
sys.exit(status)
