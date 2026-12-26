"""Bridge between the website and the model. It runs model.py and packs the results for the page; it does no modelling of its own."""
import json
import numpy as np
from dataclasses import fields
from model import simulate, Inputs, replace, END
from inputs import STRESS, SOLUTION, MARKS

ALLOWED = {f.name: f.type for f in fields(Inputs)}
def settings(text):
    d = json.loads(text) if text else {}; base = Inputs(); out = {}
    for k, v in d.items():
        if k in ALLOWED: out[k] = type(getattr(base, k))(v)
    return replace(base, **out)
def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)): return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)): return bool(x)
    if isinstance(x, (int, np.integer)): return int(x)
    if isinstance(x, (float, np.floating)): return float(f'{x:.6g}') if np.isfinite(x) else None
    return x

def couples(p, o, count=60):
    """The first couples in the run: random, not chosen."""
    N = 60 - p.start_age; w, s, i = o['world'], o['saving'], o['info']; inc = o['income']['normal']; rows = []
    for j in np.nonzero(i['ok'])[0][:count]:
        price = w['price'][j]; his, hers = int(i['lived']['customer'][j]), int(i['lived']['spouse'][j]); last = min(max(his, hers), N + END - 1)
        T = last - N + 1; out = int(inc['year'][j])
        rows.append(dict(his=min(his, N + END - 1) + 1, hers=min(hers, N + END - 1) + 1, end=last + 1, out=None if out < 0 else N + out,
                         pot=s['pot'][j, :N+1]/price[:N+1], fund=inc['funds'][j, :T+1]/price[N:N+T+1], pension=i['pen'][j]/12/price[N]))
    return rows

def pack(p, o):
    N = 60 - p.start_age; f, inc = o['insurer'], o['income']; m = np.clip(f['margin'], -.5, 1.5)
    count, edge = np.histogram(m, bins=np.arange(-.5, 1.5001, .1)); keep = ('runs_out', 'runs_out_long', 'age', 'years_without', 'curve')
    return clean(dict(
        settings={k: getattr(p, k) for k in ALLOWED if k != 'leave'}, years=N, pension_today=o['pension_today'], pot_today=o['pot_today'], emergency_today=o['emergency_today'],
        income={k: {q: inc[k][q] for q in keep} for k in inc}, customer=o['customer'],
        insurer=dict(margin=f['mean_margin'], low=f['low'], high=f['high'], loss=f['loss_chance'], pays=f['pays_all'], breakeven=f['breakeven'], items=f['items'],
                     profit=f['profit'].mean(), stay=f['stay'], hist=count/len(m), edges=edge, running=np.cumsum(f['net_by_year'])),
        verdict=[dict(side=a, test=b, value=c, ok=d) for a, b, c, d in o['verdict']], couples=couples(p, o)))

def run(text=''): p = settings(text); return json.dumps(pack(p, simulate(p, True)))
def stress_names(): return json.dumps(list(STRESS))
def stress(text, name):
    p = replace(settings(text), **STRESS[name]); o = simulate(p); f = o['insurer']
    return json.dumps(clean(dict(name=name, one=1 - f['pays_all'], own=o['income']['normal']['runs_out'], margin=f['mean_margin'], loss=f['loss_chance'])))
