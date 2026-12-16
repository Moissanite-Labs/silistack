"""Derive human-readable native measurements from all timed rounds."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
DEST=HERE/'RESULTS.md'
METHODS=('f235','p-tuned-64','q2k','int2ws')
THREADS=(1,4,8)
LABELS=('Calibration mix, cap 2.35','Distilled group 64','Q2_K','INT2 WS')


def render():
    timing=json.loads((HERE.parent/'results/native_time.json').read_text())
    methods=timing['methods']
    rounds=timing['measured_trials']
    loads=[r['load'][0] for r in timing['rounds']]+[timing['load_end'][0]]
    lines=[
        '# Batch-one decode',
        '',
        f"Median tokens/s [interquartile range width] over {rounds} shuffled rounds, "
        f"{timing['measured_tokens']} timed tokens each. Lower and upper quartiles and "
        "raw stage times accompany the [trial log](../results/native_time.json). "
        f"Sampled one-minute loads ranged from {min(loads):.2f} to {max(loads):.2f}. "
        "This shared-host measurement includes scheduling noise. See the "
        "[timing protocol](README.md#timing).",
        '',
        '| Model | 1T linear | 1T full | 4T linear | 4T full | 8T linear | 8T full |',
        '|---|---:|---:|---:|---:|---:|---:|'
    ]

    def row(values):
        lines.append('| '+' | '.join(map(str,values))+' |')

    def trial(name,t):
        return methods[name]['threads'][str(t)]

    def rate(name,t,kind):
        v=trial(name,t)[kind]['tokens_per_second']
        return f"{v['median']:.2f} [{v['iqr']:.2f}]"

    for name,label in zip(METHODS,LABELS):
        row([label]+[rate(name,t,k) for t in THREADS for k in ('linear','full')])
    lines.extend([
        '',
        '## Stage times at eight threads',
        '',
        'Median ms/token. Linear includes conversion, queueing, kernels, replays, '
        'result collection and output scaling. The queue and kernel interval overlaps '
        'linear time. Its duration does not isolate the cost of choosing a kernel. '
        'The vocabulary head includes greedy selection. Medians need not add.',
        '',
        '| Model | Conversion | Queue and kernels | Linear | Head | Full |',
        '|---|---:|---:|---:|---:|---:|'
    ])
    for name,label in zip(METHODS,LABELS):
        row([label]+[f"{trial(name,8)[k]['ms_per_token']['median']:.4f}"
                     for k in ('activation','dispatch','linear','head','full')])
    lines.extend([
        '',
        '## Paired wins for the calibration mix',
        '',
        f"Counts of strictly faster rounds against each control out of {rounds}. "
        'Each round includes every arm and thread count.',
        '',
        '| Control | 1T linear | 1T full | 4T linear | 4T full | 8T linear | 8T full |',
        '|---|---:|---:|---:|---:|---:|---:|'
    ])
    for name,label in zip(METHODS[1:],LABELS[1:]):
        row([label]+[sum(x[j]<y[j] for x,y in zip(trial('f235',t)['ns'],trial(name,t)['ns']))
                     for t in THREADS for j in (0,1)])
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    DEST.write_text(render())
