"""Tie-aware score placements and comparison pairs for the three-layer controls."""
import numpy as np


def placement(positive, negative):
    """Fraction of negatives below each positive, assigning ties half credit."""
    ref = np.sort(negative)
    left = np.searchsorted(ref, positive, side="left")
    right = np.searchsorted(ref, positive, side="right")
    return (left + right) / (2.0 * len(ref))


def paired_delta(a, b):
    """Paired AUROC difference and normal 95% interval in percentage points."""
    ai, ao = a
    bi, bo = b
    di = placement(ai, ao) - placement(bi, bo)
    do = placement(bo, bi) - placement(ao, ai)
    delta = 100 * di.mean()
    margin = 196 * np.sqrt(di.var(ddof=1) / len(di) + do.var(ddof=1) / len(do))
    return delta, delta - margin, delta + margin


REPS = ['sphere','power-unit','H','JSL','JML']
RULES = ['W1','W2','W3','equal']
CONTROLS = ['KPCA/final','KPCA-CSB/final','Maha/final','Maha++/final','Power-Maha/final',
            'H-Maha++/final','Shallow-AE','RFF-OPT','Nys-CE','Energy','RAS',
            'KPCA/sum','KPCA/zsum','KPCA/concat','Maha/sum','Maha++/sum','Power-Maha/sum','Affinity/zsum']


def contrasts(keys):
    pairs = {(k,'RAS') for k in keys}
    for arm in REPS:
        root = arm+'/'
        for w in RULES:
            r = root+w+'/'
            for a,b in [('S1',root+'S0'),('S2',r+'S1'),('S3',r+'S2'),('S3',root+'S0'),
                        ('S3-head',r+'S3'),('S2-head',r+'S2'),('S3-nearest',r+'S3'),
                        ('S1',root+'equal/S1'),('S3',root+'equal/S3')]:
                pairs.add((r+a,b))
            if r+'SW' in keys:
                for v in ['SW','span','perp','KPCA']:
                    pairs.add((r+v,root+'final/'+v))
                pairs.add((r+'SW',root+'equal/SW'))
                pairs.add((r+'SW',r+'KPCA'))
        for key in [root+'W1/S3',root+'W1/S2',root+'W1/S1',root+'final/SW',root+'S0',root+'W1/SW']:
            if key in keys:
                pairs.update((key,c) for c in CONTROLS)
    for key in keys:
        if key.startswith('JML/'):
            pairs.add((key,key.replace('JML/','JSL/')))
        if key.endswith(('+Energy','+RAS')):
            raw,logit = key.rsplit('+',1)
            pairs.update([(key,raw),(key,logit)])
            pairs.update((key,c) for c in CONTROLS)
            if '/W1/S3' in key:
                pairs.add((key,key.replace('W1/S3','S0')))
            if '/W1/SW' in key:
                pairs.add((key,key.replace('W1/SW','final/SW')))
    return sorted(pairs)
