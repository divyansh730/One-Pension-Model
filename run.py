"""Run the One Pension simulation.   python run.py          main results
                                     python run.py full     every comparison, including the tougher ones
                                     python run.py stress   stress tests"""
import sys, time
from model import *
from inputs import STRESS
pc = lambda x: f'{100*x:.1f}%'
def report(p, full=False):
    t = time.time(); o = simulate(p); c, f, inc = o['customer'], o['insurer'], o['income']
    print(f"\nONE PENSION\n{p.futures:,} random futures, {p.pool:,} couples in the insurer's group, {time.time()-t:.1f} seconds")
    print(f"Product: {pc(1-p.emergency_share)} pension, {pc(p.emergency_share)} emergency money, pension rises {pc(p.pension_rise)} a year until both have died")
    lo, mid, hi = o['pension_today']; print(f"Pension at 60 in today's money: Rs {mid:,.0f} a month (8 in 10 futures: Rs {lo:,.0f} to {hi:,.0f})")
    print("\nCUSTOMER: same money, same income, kept in their own fund instead")
    for k, nm in (('normal', 'All futures'), ('bad_start', f'Fund falls {p.bad_start:.0%} in year 1')):
        r = inc[k]; print(f"  {nm:<27} own fund runs out {pc(r['runs_out']):>6}  | if one spouse lives 36+ years after 60: {pc(r['runs_out_long']):>6} | typical age {r['age']:.0f}, {r['years_without']:.0f} years without income")
    print(f"  One Pension stops only if the insurer cannot pay: {pc(1-f['pays_all'])}")
    print(f"\nINSURER\n  Average margin {pc(f['mean_margin'])} | 1-in-100 bad case {pc(f['low'])} | loses money in {pc(f['loss_chance'])} of futures | breaks even in year {f['breakeven']}")
    print(f"  Can pay every pension in {pc(f['pays_all'])} of futures | customers still in the plan at 60: {pc(f['stay'][-1])}\n\nVERDICT")
    for side, test, got, ok in o['verdict']: print(f"  {'PASS' if ok else 'FAIL'}  {side:<9} {test} ({pc(got)})")
    if full:
        print(f"\nFULL COMPARISON: whole pot, random emergencies, spending that follows actual inflation\n{'':<20}{'Runs out':>10}{'Falls short':>13}{'Typical left to family':>25}{'Overall score':>15}")
        for k, v in c.items(): print(f"{k:<20}{pc(v['runs_out']):>10}{pc(v['short']):>13}{v['legacy']:>25,.0f}{v['score']:>15.2f}")
        print("'Own fund, careful' re-plans its spending every year. Its income swings, but at average risk dislike it scores higher than One Pension.")
    return o
def stress():
    print(f"\n{'':<52}{'One Pension stops':>18}{'Own fund out':>14}{'Margin':>9}{'Loss':>8}")
    for s, x in STRESS.items():
        v = simulate(replace(Inputs(), **x)); f = v['insurer']; print(f"{s:<52}{pc(1-f['pays_all']):>18}{pc(v['income']['normal']['runs_out']):>14}{pc(f['mean_margin']):>9}{pc(f['loss_chance']):>8}")
if __name__ == '__main__':
    a = sys.argv[1] if len(sys.argv) > 1 else ''
    stress() if a == 'stress' else report(Inputs(), a == 'full')
