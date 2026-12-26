"""One Pension simulation. Needs only numpy.
simulate(inputs) puts the customer and the insurer through the same random futures."""
import numpy as np
from inputs import Inputs, IALM, NIFTY, TABLE_YEAR, MARKS, replace
END = 55                                    # years followed after 60 (spouse then 112)
FIRST, SECOND = 13/24, 11/24                # weights for monthly pensions paid at the start of each month

def rng_for(p, *tag): return np.random.default_rng([p.seed, *tag])   # separate stream per step, so changing one input keeps the luck the same

# ---------------------------------------------------------------- 1. the world
def make_world(p):
    n, T = p.futures, 60 - p.start_age + END
    r = rng_for(p, 1); on = float(p.random)
    zy, zc, level = r.standard_normal((n, T)), r.standard_normal((n, T)), r.standard_normal(n)*p.yield_mean_sd*on
    trend = np.clip(p.improvement + p.improvement_sd*on*r.standard_normal(n), -.01, .035)
    stay = np.exp(p.leave_sd*on*r.standard_normal(n)); costs = np.exp(p.cost_sd*on*r.standard_normal(n))
    # shares: real Nifty years in 3-year blocks, shifted to the chosen average
    h = np.log1p(NIFTY); h = h - h.mean(); L = len(h)
    first = r.integers(0, L, (n, T//3 + 1))
    shock = h[(first[:, :, None] + np.arange(3)) % L].reshape(n, -1)[:, :T] * p.equity_vol * on
    equity = np.expm1(np.log1p(p.equity_return + .7*level)[:, None] + shock)
    y = np.empty((n, T+1)); c = np.empty((n, T)); y[:, 0] = p.bond_yield_now; prev = np.full(n, p.inflation_now)
    ym, cm = p.bond_yield + level, p.inflation + .7*level
    for t in range(T):
        c[:, t] = np.maximum(cm + p.cpi_memory*(prev - cm) + p.cpi_sd*on*(.3*zy[:, t] + .954*zc[:, t]), -.02); prev = c[:, t]
        y[:, t+1] = np.maximum(y[:, t] + p.yield_pull*(ym - y[:, t]) + p.yield_sd*on*zy[:, t], .015)
    bond = np.maximum(y[:, :-1] - 6.5*np.diff(y, axis=1), -.25)
    N = 60 - p.start_age
    if p.first_year_fall: equity[:, N] = -p.first_year_fall
    save = p.saving_equity*equity + (1 - p.saving_equity)*bond
    ret = p.retire_equity*equity + (1 - p.retire_equity)*bond
    price = np.cumprod(np.concatenate([np.ones((n, 1)), 1 + c], 1), 1)     # price level, 1 at joining
    return dict(save=save, ret=ret, y=y, cpi=c, price=price, trend=trend, stay=stay, costs=costs, equity=equity, bond=bond)

# ---------------------------------------------------------------- 2. lifespans
def death_rates(p, who, trend):
    """Yearly death rates by future, from joining until END years after 60."""
    T = 60 - p.start_age + END; ages = p.start_age + np.arange(T) - (p.spouse_gap if who == 'spouse' else 0)
    # insured-lives table throughout: the pension is automatic, so members are ordinary customers, not people who chose an annuity
    base = [IALM[min(max(a, 25), 115)]*(1. if who == 'customer' else p.women) for a in ages]
    years = p.start_year + np.arange(T) - TABLE_YEAR
    return np.minimum(np.array(base)*(1 - np.atleast_1d(trend)[:, None])**years, 1.)

def survival(q): return np.concatenate([np.ones((len(q), 1)), np.cumprod(1 - q, 1)], 1)

GRID = np.linspace(.0, .16, 161)
class PensionPrice:
    """Cost at any age of 1 a year, rising each year, paid monthly. Uses the insurer's pricing death rates."""
    def __init__(s, sh, sw, rise):
        n = len(sh) - 1; s.tab = {k: np.zeros((n+1, len(GRID))) for k in ('both', 'customer', 'spouse')}
        k = np.arange(n); disc = (1 + rise)**k * (1 + GRID[:, None])**-(k + SECOND)
        for t in range(n):
            a, b = (np.append(x[t:]/x[t], np.zeros(t)) if x[t] > 0 else np.zeros(n+1) for x in (sh, sw))
            for name, z in (('both', 1-(1-a)*(1-b)), ('customer', a), ('spouse', b)):
                s.tab[name][t] = disc @ (FIRST*z[:-1] + SECOND*z[1:])
    def __call__(s, name, t, rate): return np.interp(rate, GRID, s.tab[name][t])

def price_tables(p, rise):
    N = 60 - p.start_age
    sh, sw = (survival(death_rates(p, w, p.price_improvement)[:, N:])[0] for w in ('customer', 'spouse'))
    return PensionPrice(sh, sw, rise)

# ---------------------------------------------------------------- 3. saving years
def saving(p, w):
    """Pots for one customer who keeps paying: One Pension and the do-it-yourself fund."""
    N, n = 60 - p.start_age, p.futures; k = np.arange(N)
    pay = 12*p.contribution*(1 + p.step_up)**k
    q = np.array([IALM[p.start_age + i] for i in k])
    due = np.array([(pay[i+1:]*1.06**-(k[i+1:] - i - .5)).sum() + pay[i]/2 for i in k])   # contributions still due if death is this year
    charge = (1 + p.cover_margin)*q*due
    def grow(net, fee):
        pot = np.zeros((n, N+1)); fees = np.zeros((n, N))
        for t in k:
            r = w['save'][:, t]; end = pot[:, t]*(1 + r) + net[t]*(1 + r/2); fees[:, t] = fee*(pot[:, t] + end)/2; pot[:, t+1] = end - fees[:, t]
        return pot, fees
    pot, fees = grow(pay*(1 - p.contribution_fee) - charge, p.fund_fee)
    own, _ = grow(pay - charge, p.own_fee)          # same term cover bought separately at the same price
    alone, _ = grow(pay, p.own_fee)
    return dict(pay=pay, q=q, charge=charge, pot=pot, fees=fees, own=own, own_nocover=alone)

# ---------------------------------------------------------------- 4. the customer
def customer(p, w, s, tables):
    """One couple per future, all of whom keep paying. Same luck under every option."""
    N, n = 60 - p.start_age, p.futures; r = rng_for(p, 2)
    dead = {}
    for who in ('customer', 'spouse'):
        S = survival(death_rates(p, who, w['trend'])); dead[who] = (S[:, 1:] > r.random((n, 1))).sum(1)      # full years lived from joining
    both = np.maximum(dead['customer'], dead['spouse']); ok = both >= N                                        # someone reaches retirement
    bills = r.random((n, END)) < p.emergency_chance
    first_gone = dead['customer'] < N; spouse_gone = dead['spouse'] < N
    y60 = w['y'][:, N]; rate = np.maximum(y60 + p.long_bond_extra - p.pension_margin, .005)
    kind = lambda T, nm: T(nm, 0, rate)
    def first_pension(T, money):                    # yearly pension in the first year; a widow gets the planned pension
        return np.where(spouse_gone & ~first_gone, money/kind(T, 'customer'), money/kind(T, 'both'))
    keep = p.emergency_share; rising, level = tables
    pen = first_pension(rising, (1-keep)*s['pot'][:, N]); lev = first_pension(level, (1-keep)*s['own'][:, N])
    need0 = pen.copy(); cpi = w['price'][:, N:]/w['price'][:, [N]]
    alive = (N + np.arange(END))[None, :] < both[:, None] + 1; alive &= ok[:, None]                           # paid through the year of the last death
    rises = pension_index(p, w)
    names = ['One Pension', 'Own fund', 'Own fund, careful', 'Fixed annuity']
    pots = [keep*s['pot'][:, N], s['own'][:, N].copy(), s['own'][:, N].copy(), keep*s['own'][:, N]]
    live = np.zeros((4, n, END)); gone = np.zeros((4, n), bool); eaten = np.zeros((4, n), bool); track = np.zeros((4, n, END+1)); left = np.zeros((4, n))
    real = 1.025
    for i in range(4): track[i, :, 0] = pots[i]
    for t in range(END):
        a = alive[:, t]; need = need0*cpi[:, t]; bill = np.where(bills[:, t], p.emergency_cost*need, 0.); g = 1 + w['ret'][:, N+t] - p.own_fee
        for i in range(4):
            income = pen*rises[:, t] if i == 0 else (lev if i == 3 else 0.)
            gone[i] |= a & (income + pots[i] < .5*need)          # money has run out: under half of normal spending left
            if i in (0, 3): eaten[i] |= a & (income < .75*need)   # pension alone no longer covers three quarters of spending
            want = need
            if i == 2:
                m = max(40 - t, 5); want = np.maximum(pots[i] - bill, 0)/((1 - real**-m)/(1 - 1/real))
            spent = np.minimum(want + bill, income + pots[i])
            living = np.maximum(spent - bill, p.support_floor*need)
            live[i, :, t] = np.where(a, living/cpi[:, t], 0.)
            pots[i] = np.where(a, (income + pots[i] - spent)*g, pots[i])
            last = a & (~alive[:, t+1] if t+1 < END else True)
            left[i] = np.where(last, pots[i]/cpi[:, t+1], left[i]); track[i, :, t+1] = np.where(a, pots[i], np.nan)
    out = {}; yrs = alive.sum(1); base = need0[:, None]
    u = lambda c: c**(1 - p.caution)/(1 - p.caution); disc = p.patience**np.arange(END)
    for i, nm in enumerate(names):
        c = live[i]/base; short = alive & (c < .75); badly = alive & (c < .5)
        U = (np.where(alive, u(np.where(alive, c, 1.)), 0.)*disc).sum(1)
        if p.legacy_weight: U = U + p.legacy_weight*p.patience**yrs*(u(1 + left[i]/need0/p.legacy_weight) - u(1.))
        A = (alive*disc).sum(1)
        same = ((1 - p.caution)*U[ok].mean()/A[ok].mean())**(1/(1 - p.caution))
        out[nm] = dict(runs_out=gone[i][ok].mean(), eroded=eaten[i][ok].mean(), short=short.any(1)[ok].mean(), badly=badly.any(1)[ok].mean(), short_years=short.sum(1)[ok & short.any(1)].mean() if (ok & short.any(1)).any() else 0.,
                       average=(np.where(alive, c, 0).sum(1)[ok]/yrs[ok]).mean(), worst=np.percentile(np.where(alive, c, 9.).min(1)[ok], 5),
                       legacy=np.median(left[i][ok]/w['price'][:, N][ok]), legacy_mean=(left[i][ok]/w['price'][:, N][ok]).mean(), score=same)
    now = w['price'][:, N]
    info = dict(lived=dead, alive=alive, ok=ok, live=live, track=track, need=need0, cpi=cpi, pen=pen, level=lev, years=yrs, first_gone=first_gone, names=names, left=left,
                pension_today=pen/12/now, pot_today=s['pot'][:, N]/now, emergency_today=keep*s['pot'][:, N]/now)
    return out, info

def income_test(p, w, s, info, fall=0.):
    """Like for like: the money that buys the pension is instead kept in a self-managed fund that pays out the same income."""
    N = 60 - p.start_age; ok = info['ok']; fund = (1 - p.emergency_share)*s['pot'][:, N]; year = np.full(p.futures, -1); funds = np.zeros((p.futures, END+1)); funds[:, 0] = fund; curve = []
    for t in range(END):
        pay = info['pen']*(1 + p.pension_rise)**t; on = info['alive'][:, t]
        year = np.where(on & (year < 0) & (fund < pay*.999), t, year)
        fund = np.maximum(fund - pay, 0)*(1 - fall if fall and t == 0 else 1 + w['ret'][:, N+t] - p.own_fee)
        funds[:, t+1] = fund; curve.append((year[ok] >= 0).mean())
    out = year[ok] >= 0; lived = info['years'][ok]; long = lived > 35
    return dict(runs_out=out.mean(), runs_out_long=out[long].mean() if long.any() else 0., long_share=long.mean(), curve=curve, year=year, funds=funds, age=60 + float(np.median(year[ok][out])) if out.any() else None,
                years_without=float((lived - year[ok])[out].mean()) if out.any() else 0.)

# ---------------------------------------------------------------- 5. the insurer
def pension_index(p, w):
    """Size of the pension relative to its first year."""
    return np.broadcast_to((1 + p.pension_rise)**np.arange(END+1), (p.futures, END+1))

def draw(p, n, q, *tag):
    if not p.random: return n*q
    return rng_for(p, 3, *tag).binomial(n.astype(np.int64), np.broadcast_to(np.clip(q, 0, 1), n.shape)).astype(float)

def insurer(p, w, s, tables):
    N, F = 60 - p.start_age, p.futures; qh, qs = death_rates(p, 'customer', w['trend']), death_rates(p, 'spouse', w['trend'])
    couple = np.full(F, float(p.pool)); lone, widow = np.zeros(F), np.zeros(F)
    items = {k: np.zeros((F, N+END)) for k in ('Fund fee', 'Contribution fee', 'Pension margin', 'Death cover margin', 'Commission', 'Selling and set-up', 'Admin and investment', 'Tax', 'Cost of capital')}
    inforce = np.zeros((F, N+1)); claims = np.zeros((F, N)); k = np.arange(N); x = p.cost_scale*w['costs']
    for t in k:
        paying, all_ = couple + lone, couple + lone + widow; inforce[:, t] = all_
        P, ch = s['pay'][t], s['charge'][t]; net = s['pay'] - s['charge']
        yl = w['y'][:, t] + p.long_bond_extra
        set_aside = (net[t+1:]*(1 + yl[:, None])**-(k[t+1:] - t - .5)).sum(1) + net[t]/2
        dh, dl = draw(p, couple, qh[:, t], t, 0), draw(p, lone, qh[:, t], t, 1)
        w_ok = draw(p, dh, 1 - qs[:, t], t, 2); couple1 = couple - dh; ds = draw(p, couple1, qs[:, t], t, 3); wd = draw(p, widow, qs[:, t], t, 4)
        cost = (dh + dl)*set_aside; claims[:, t] = dh + dl
        pot, end = s['pot'][:, t], s['pot'][:, t+1]
        items['Contribution fee'][:, t] = p.contribution_fee*P*all_
        items['Fund fee'][:, t] = s['fees'][:, t]*all_
        items['Death cover margin'][:, t] = ch*paying - cost
        items['Commission'][:, t] = -x*(p.commission_first if t == 0 else p.commission_later)*P*paying
        if t == 0: items['Selling and set-up'][:, t] = -x*(p.setup_cost + p.selling_first*P)*paying
        items['Admin and investment'][:, t] = -(x*p.admin*w['price'][:, t] + p.invest_saving*(pot + end)/2)*all_
        items['Cost of capital'][:, t] = -p.capital_multiple*p.capital_cost*(p.capital_pot*(pot + end)/2*all_ + p.capital_cover*set_aside*paying)
        go = np.clip((p.leave[t] if t < 5 else p.leave_later)*p.leave_scale*w['stay'], 0, .9)
        c2, l2 = couple1 - ds, lone - dl + ds; widow = widow - wd + w_ok
        couple, lone = c2 - draw(p, c2, go, t, 5), l2 - draw(p, l2, go, t, 6)
    inforce[:, N] = couple + lone + widow
    # retirement: price the pensions, then follow the pool
    T = tables[0]; y60 = w['y'][:, N]; rate = np.maximum(y60 + p.long_bond_extra - p.pension_margin, .005)
    money = (1 - p.emergency_share)*s['pot'][:, N]
    pj, pl = money/T('both', 0, rate), money/T('customer', 0, rate)
    nb, nc, ns, nl = couple, np.zeros(F), widow, lone                  # both alive, only customer, only spouse, joined retirement alone
    prem = money*(couple + lone + widow); assets = prem*(1 - x*p.pension_setup); book = y60 + p.long_bond_extra; growth = np.ones(F)
    pension_paid = np.zeros((F, END)); survivors = np.zeros((F, END+1)); held = np.zeros((F, END+1))
    index = pension_index(p, w)
    def reserve(t):
        up = index[:, t]
        return up*(pj*(nb*T('both', t, rate) + nc*T('customer', t, rate) + ns*T('spouse', t, rate)) + pl*nl*T('customer', t, rate))
    R = reserve(0); start_gap = prem - R
    for t in range(END):
        i = N + t; survivors[:, t] = nb + nc + ns + nl; held[:, t] = R; up = index[:, t]
        a, b = qh[:, i], qs[:, i]
        dh = draw(p, nb, a, i, 0); dboth = draw(p, dh, b, i, 1); ds = draw(p, nb - dh, b, i, 2)
        b2 = nb - dh - ds; c2 = nc - draw(p, nc, a, i, 3) + ds; s2 = ns - draw(p, ns, b, i, 4) + dh - dboth; l2 = nl - draw(p, nl, a, i, 5)
        paid = up*(pj*(FIRST*(nb+nc+ns) + SECOND*(b2+c2+s2)) + pl*(FIRST*nl + SECOND*l2)); pension_paid[:, t] = paid
        nb, nc, ns, nl = b2, c2, s2, l2; R1 = reserve(t+1) if t+1 < END else np.zeros(F)
        interest = (R - paid*FIRST)*book; cost = x*p.admin*w['price'][:, i]*survivors[:, t] + p.invest_pension*R
        items['Pension margin'][:, i] = R + interest - paid - R1 + (start_gap if t == 0 else 0)
        items['Admin and investment'][:, i] = -cost - (x*p.pension_setup*prem if t == 0 else 0)
        items['Cost of capital'][:, i] = -p.capital_multiple*p.capital_cost*p.capital_pension*R
        assets = assets + (assets - (paid + cost)*FIRST)*book - paid - cost; growth *= 1 + book
        book = book + (w['y'][:, i+1] + p.long_bond_extra - book)/p.rate_lock_years; R = R1
    profit = sum(v for q, v in items.items() if q not in ('Tax', 'Cost of capital')); items['Tax'] = -p.tax*profit
    net = profit + items['Tax'] + items['Cost of capital']; v = (1 + p.hurdle)**-(np.arange(N+END) + .5)
    pv = (net*v).sum(1)/p.pool; ape = 12*p.contribution
    need = np.where(prem > 0, np.maximum(-assets/growth, 0)/np.maximum(prem, 1), 0)
    cap = p.capital_multiple*p.capital_pension
    return dict(profit=pv, margin=pv/ape, mean_margin=pv.mean()/ape, loss_chance=(pv < 0).mean(), low=np.percentile(pv, 1)/ape, high=np.percentile(pv, 99)/ape,
                tail=pv[pv <= np.percentile(pv, 1)].mean()/ape, items={q: (x_*v).sum(1).mean()/p.pool for q, x_ in items.items()}, running=np.cumsum(net, 1)/p.pool,
                breakeven=breakeven(net.mean(0)), net_by_year=net.mean(0)/p.pool, stay=(inforce/p.pool).mean(0), survivors=survivors, held=held, pension_paid=pension_paid,
                capital_needed=np.percentile(need, 99), pays_all=(need <= cap).mean(), pays_all_nocap=(need <= 0).mean(), capital_held=cap, pj=pj, rate=rate, claims=claims)

def breakeven(net):
    """First year in which the running total is above zero."""
    up = np.nonzero(np.cumsum(net) > 0)[0]
    return int(up[0]) + 1 if len(up) else None

# ---------------------------------------------------------------- 6. people who leave early
def leavers(p, s):
    N = 60 - p.start_age; go = [p.leave[t] if t < 5 else p.leave_later for t in range(N)]; paid = np.cumsum(s['pay'])
    return dict(vs_own=[float(np.median(s['pot'][:, t+1]/s['own_nocover'][:, t+1])) for t in range(N)], below_paid=[float((s['pot'][:, t+1] < paid[t]).mean()) for t in range(N)], share=go)

# ---------------------------------------------------------------- 7. run everything
def simulate(p=Inputs(), detail=False):
    w = make_world(p); s = saving(p, w); tables = (price_tables(p, p.pension_rise), price_tables(p, 0.))
    c, info = customer(p, w, s, tables); f = insurer(p, w, s, tables)
    out = dict(customer=c, insurer=f, leavers=leavers(p, s), pension_today=np.percentile(info['pension_today'], [10, 50, 90]), pot_today=np.median(info['pot_today']),
               emergency_today=np.median(info['emergency_today']))
    out['income'] = dict(normal=income_test(p, w, s, info), bad_start=income_test(p, w, s, info, p.bad_start))
    out['verdict'] = verdict(out)
    if detail: out.update(world=w, saving=s, info=info, tables=tables)
    return out

def verdict(o):
    a, b = o['customer']['One Pension'], o['customer']['Own fund']; f = o['insurer']; stop = 1 - f['pays_all']
    cut = lambda r: 1 - stop/r if r else 0.
    n, d = o['income']['normal']['runs_out'], o['income']['bad_start']['runs_out']
    return [('Customer', 'Cuts the chance of income running out by at least half', cut(n), cut(n) >= MARKS['run_out_cut']),
            ('Customer', 'Does the same after a bad first year', cut(d), cut(d) >= MARKS['run_out_cut']),
            ('Customer', 'Overall score beats an own fund paying the same income', a['score']/b['score'] - 1, a['score'] > b['score']),
            ('Insurer', 'Average margin above 15%', f['mean_margin'], f['mean_margin'] > MARKS['margin']),
            ('Insurer', 'Loses money in fewer than 10% of futures', f['loss_chance'], f['loss_chance'] < MARKS['loss_chance']),
            ('Insurer', 'Can pay every pension in 99% of futures', f['pays_all'], f['pays_all'] >= MARKS['pays_all'])]
