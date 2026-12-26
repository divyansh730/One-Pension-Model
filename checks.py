"""Checks that the model calculates correctly. Run: python checks.py"""
import numpy as np
from model import *
import model as M
R = []
def check(name, got, want, tol):
    ok = abs(got - want) <= tol*max(abs(want), 1e-9) if want else abs(got) <= tol
    R.append(ok); print(('OK    ' if ok else 'WRONG ') + f'{name}: {got:,.4f} (expected {want:,.4f})')
from inputs import SOLUTION
same = all(getattr(Inputs(), k) == v for k, v in SOLUTION.items()); R.append(same); print(('OK    ' if same else 'WRONG ') + 'Product terms match the agreed solution')
flat = replace(Inputs(), random=False, futures=1)
# 1. earlier figures
B, g = .007999282899, .10; t = np.arange(END+1)
S = lambda x: np.exp(-B/g*np.exp(g*(x-60))*(np.exp(g*t)-1))
check('Earlier pension per crore a month, same inputs', 1e7/PensionPrice(S(60), S(57), .05)('both', 0, .0601)/12, 34005.56, .005)
w = make_world(flat); w['save'][:] = .09; s = saving(flat, w)
check('Earlier pot at 60 (64.2 lakh), exact death rates now used', s['pot'][0, -1], 6423930, .005)
check('Earlier death cover charge at 42, a month', s['charge'][7]/12, 300.94, .03)
# 2. insurer accounting: price at exactly what it earns, everyone dies on schedule -> no margin
fair = replace(flat, pension_margin=0., yield_pull=0., bond_yield_now=.07, bond_yield=.07); w = make_world(fair); s = saving(fair, w)
f = insurer(fair, w, s, (price_tables(fair, .05), price_tables(fair, 0.)))
check('Pension margin when priced at cost, share of money held', f['items']['Pension margin']/f['held'][0, 0], 0., 1e-4)
A = f['held'][:, 0]; paid = f['pension_paid'][0]; v = 1.073**-np.arange(END)
check('Value of pensions paid = money put in', (paid*(1.073**-(np.arange(END)+SECOND))).sum(), A[0], .001)
# 3. lifespans: simulated against tables
p = replace(Inputs(), futures=40000, improvement_sd=0.); w = make_world(p); S60 = survival(death_rates(p, 'customer', w['trend'][:1])); o, info = customer(p, w, saving(p, w), (price_tables(p, .05), price_tables(p, 0.)))
q = death_rates(p, 'customer', w['trend'][:1])[0]; qq = death_rates(p, 'spouse', w['trend'][:1])[0]
a, b = (np.concatenate([[1], np.cumprod(1-x)]) for x in (q, qq)); N = 25
want = (1-(1-a)*(1-b))[N:N+END].sum()/(1-(1-a[N])*(1-b[N]))
check('Average years a pension is paid', info['years'][info['ok']].mean(), want, .01)
def years_left(factor):
    s, e = 1., 0.
    for a in range(60, 116): q = min(IALM[a]*factor, 1); e += s*(1 - q/2); s *= 1 - q
    return e
check('Extra years women live after 60 (SRS 2016-20: 1.7)', years_left(Inputs().women) - years_left(1.), 1.7, .10)
# 4. one couple, recomputed by a separate plain loop
p = replace(Inputs(), futures=400); o = simulate(p, True); I, W = o['info'], o['world']; worst = 0
rb = rng_for(p, 2); rb.random((400, 1)); rb.random((400, 1)); bills = rb.random((400, END)) < p.emergency_chance
for c in range(400):
    if not I['ok'][c]: continue
    pot = .2*o['saving']['pot'][c, 25]; pen = I['pen'][c]; price = 1.
    for t in range(END):
        if not I['alive'][c, t]: break
        need = I['need'][c]*price; have = pen + pot; bill = need if bills[c, t] else 0; pay = min(need+bill, have)
        worst = max(worst, abs(max(pay-bill, .25*need)/price - I['live'][0][c, t])/need)
        pot = (have-pay)*(1+W['ret'][c, 25+t]-p.own_fee); pen *= 1.05; price *= 1+W['cpi'][c, 25+t]
check('One Pension households, largest gap between two methods', worst, 0., 1e-9)
# 5. world averages
p = replace(Inputs(), futures=40000, yield_mean_sd=0.); w = make_world(p)
check('Average share return, compound', np.expm1(np.log1p(w['equity']).mean()), .09, .02)
check('Saving fund growth before fees, as stated in the solution', np.expm1(np.log1p(w['save'][:, :25]).mean()), .09, .02)
check('Average inflation after settling', w['cpi'][:, 20:].mean(), .05, .02)
check('Average bond yield after settling', w['y'][:, 20:].mean(), .07, .02)
check('Yearly swings in shares', np.log1p(w['equity']).std(), np.log1p(NIFTY).std(), .02)
# 6. sharing the risk: same world for everyone, only lifespans differ
calm = replace(Inputs(), equity_vol=0., yield_sd=0., cpi_sd=0., yield_mean_sd=0., improvement_sd=0., leave_sd=0., cost_sd=0., futures=3000)
sd = [simulate(replace(calm, pool=n))['insurer']['margin'].std() for n in (100, 10000)]
check('Luck shrinks 10x when the group is 100x bigger', sd[0]/sd[1], 10., .10)
# 7. different random draws
m = [simulate(replace(Inputs(), seed=x)) for x in range(1, 9)]
print('Spread across 8 random seeds: insurer margin %.3f-%.3f, own fund runs out %.3f-%.3f' % (min(x['insurer']['mean_margin'] for x in m), max(x['insurer']['mean_margin'] for x in m), min(x['customer']['Own fund']['runs_out'] for x in m), max(x['customer']['Own fund']['runs_out'] for x in m)))
print(f'{sum(R)} of {len(R)} checks passed')
