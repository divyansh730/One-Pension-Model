"""One Pension model: every input, with where it came from.
Change values here, or pass a changed copy to model.simulate()."""
from dataclasses import dataclass, field, replace
import numpy as np

# ---------------------------------------------------------------- published data
# Indian Assured Lives Mortality 2012-14, ages 25-65 (male insured lives).
IALM = dict(zip(range(25, 66), [.000931,.000931,.000934,.000942,.000956,.000977,.001005,.001042,.001086,.00114,
 .001202,.001275,.001358,.001453,.00156,.00168,.001815,.001969,.002144,.002345,.002579,.002851,.003168,.003536,.003958,
 .004436,.004969,.00555,.006174,.006831,.007513,.008212,.008925,.009651,.010393,.011162,.011969,.012831,.013765,.014792,.015932]))
# Same table, ages 66-115
IALM.update(dict(zip(range(66, 116), [.017206,.018635,.02024,.02204,.024058,.026314,.028832,.031638,.034757,.038221,.042061,.046316,.051024,.056231,
 .061985,.068338,.07535,.083082,.091601,.100979,.111291,.122616,.135037,.148639,.163507,.179726,.19738,.216547,.237302,.259706,.283813,.309659,
 .337265,.36663,.397733,.430529,.46495,.500904,.538278,.576942,.616752,.657553,.699191,.741515,.784383,.827673,.871285,.915145,.959214,1.])))
# Indian Individual Annuitant's Mortality Table 2012-15, ages 40-115 (men and women combined).
ANNUITANT = dict(zip(range(40, 116), [.001234,.001332,.001438,.001553,.001679,.001815,.001964,.002125,.002302,.002495,
 .002705,.002936,.003188,.003464,.003768,.004101,.004468,.004871,.005316,.005807,.006349,.006948,.007612,.008347,.009163,
 .01007,.011077,.012198,.013447,.01484,.016393,.018128,.020067,.022236,.024662,.027379,.030422,.03383,.037651,.041932,
 .04673,.052106,.058127,.064868,.07241,.08084,.090252,.100746,.112428,.125408,.139798,.155712,.17326,.192548,.213673,
 .236719,.261749,.288807,.317906,.349031,.382129,.417111,.453851,.49219,.531933,.572866,.614755,.657357,.700435,.743762,
 .787136,.830382,.873364,.915987,.958198,.99999]))
# Both tables: IRDAI Annual Report 2021-22, Annexure 10. TABLE_YEAR is the middle of the data period.
TABLE_YEAR = 2014
# Nifty 50 calendar-year returns with dividends, 2001-2025. Source: strota.in/nifty-50-returns
NIFTY = np.array([-15.0,5.3,76.6,13.0,38.6,41.9,56.8,-51.3,77.6,19.2,-23.8,29.4,8.1,32.9,-3.0,4.4,30.3,4.6,13.5,16.1,25.6,5.7,21.3,10.1,11.9])/100
# 10-year government bond yield, end-March 2010-2025. Source: Economic Survey 2025-26, Table 3.7 (FBIL/FIMMDA)
YIELD = np.array([7.86,8.00,8.63,7.98,8.84,7.84,7.55,7.00,7.59,7.34,6.73,6.32,6.83,7.31,7.11,6.62])/100
# Consumer price inflation 2001-2025. Source: World Bank via FRED, series FPCPITOTLZGIND
CPI = np.array([3.78,4.30,3.81,3.77,4.25,5.80,6.37,8.35,10.88,11.99,8.91,9.48,10.02,6.67,4.91,4.95,3.33,3.94,3.73,6.62,5.13,6.70,5.65,4.95,2.40])/100
# Share of customers still paying after 1-5 years, by number of policies, H1 FY27, 21 insurers.
# Source: Cafemutual, 24 Nov 2026. Go Digit and Bandhan left out (too new / erratic).
PERSISTENCY = np.array([[85.67,75.10,73.32,69.41,65.01],[83,74,69,65,61],[82.8,74.8,68.4,62.7,59.4],[81.3,72,65.8,63.5,58.4],
 [80.83,69.1,59.53,55.68,50.2],[80.1,71.39,64.44,61.79,54.32],[79.8,67,59.7,55.1,51.9],[79.18,67.19,62.19,59.87,54.22],
 [78.74,67.02,61.17,58.27,53.76],[78.6,68,64.7,59.1,50.2],[74.47,58.06,51.35,49.13,45.25],[73.64,55.34,51.56,53.59,53.38],
 [71.9,66.4,63,59.6,57.6],[71.7,62.1,56.3,53.7,42.8],[70.8,62.62,58.07,52.57,38.19],[67.66,55.14,46.37,41.87,35.44],
 [67.58,57.29,55.99,51.89,48.33],[64,55,45,39,41],[64,47.2,45.6,41.7,36.9],[63.9,49.2,45.8,44.9,36.4],[52.8,30.4,26.1,22.1,16.4]])/100

# ---------------------------------------------------------------- settings
@dataclass(frozen=True)
class Inputs:
    # customer
    start_age: int = 35            # age at joining
    spouse_gap: int = 3            # spouse is younger by this many years
    contribution: float = 5000     # rupees a month in year 1
    step_up: float = .05           # yearly rise in contributions
    # product
    emergency_share: float = .20   # share of the pot kept accessible at 60
    pension_rise: float = .05      # fixed yearly rise in the pension
    contribution_fee: float = .03
    fund_fee: float = .0125
    cover_margin: float = .30      # added to expected death claims
    pension_margin: float = .010   # insurer prices pensions this far below the return it can lock in at 60
    price_improvement: float = .010  # yearly fall in death rates the insurer allows for when pricing
    # world: averages
    equity_return: float = .090    # long-run compound return. Set so the saving fund grows 9% a year before fees, as the solution states.
                                   # Cautious: Nifty with dividends made 14.4% since 2001 and 12.0% since 2010
    equity_vol: float = 1.0        # 1.0 = as bumpy as 2001-2025
    bond_yield: float = .070       # long-run 10-year yield. 2010-25 average 7.5%; 7.23% on 12 Dec 2026 (worldgovernmentbonds.com)
    bond_yield_now: float = .072
    long_bond_extra: float = .003  # longer bonds over 10-year. CCIL, 30 Dec 2025: 15-year 7.01% v 10-year 6.69%
    inflation: float = .050        # long-run. 2001-25 average 6.0%; last 10 years 4.7%
    inflation_now: float = .040
    improvement: float = .010      # yearly fall in death rates. Matches the UN-based rise in Indian life expectancy at 60, from 18 (2015) to over 21 (2050)
    women: float = .83             # women's death rates relative to men's. Gives the 1.7-year gap at 60 in SRS 2016-20
    # world: uncertainty
    improvement_sd: float = .004   # nobody knows the true trend. ASSUMPTION
    yield_mean_sd: float = .0075   # nobody knows the long-run level. ASSUMPTION
    yield_sd: float = .0057        # yearly changes 2010-25
    yield_pull: float = .30        # yearly pull back to average, fitted 2010-25
    cpi_sd: float = .016           # fitted 2001-25
    cpi_memory: float = .80        # fitted 2001-25
    first_year_fall: float = 0.0   # stress: forced share-market fall in the first year of retirement
    bad_start: float = .20         # bad-start test: the whole self-managed fund falls this much in the first year of retirement
    saving_equity: float = .60     # share of the fund in shares before 60
    retire_equity: float = .40     # share of self-managed money in shares after 60
    own_fee: float = .010          # yearly cost of a self-managed fund. ASSUMPTION
    emergency_chance: float = .05  # yearly chance of a large bill. ASSUMPTION
    emergency_cost: float = 1.0    # size of the bill, in years of normal spending. ASSUMPTION
    # customers leaving: median of 21 insurers for years 1-5, then an assumption
    leave: tuple = (.255, .108, .103, .074, .089)
    leave_later: float = .06       # each year after year 5. ASSUMPTION: a little below the 7-9% seen in years 4 and 5
    leave_scale: float = 1.0
    leave_sd: float = .20
    # insurer costs. ALL ASSUMPTIONS: insurers do not publish them by product
    commission_first: float = .15
    commission_later: float = .03
    setup_cost: float = 3500
    selling_first: float = .10
    admin: float = 600
    invest_saving: float = .0015
    invest_pension: float = .0010
    pension_setup: float = .01
    cost_scale: float = 1.0        # commission and running costs come to about 10% of premiums; SBI Life's FY26 total cost ratio was 10.6%
    cost_sd: float = .15           # real costs can miss the plan. ASSUMPTION
    tax: float = .1456             # life insurers: 12.5% plus surcharge and cess
    capital_pot: float = .01
    capital_cover: float = .003
    capital_pension: float = .04
    capital_multiple: float = 1.8
    capital_cost: float = .05
    hurdle: float = .11            # return shareholders expect
    rate_lock_years: float = 15    # pension money is reinvested at new rates over about this long
    # how much customers dislike risk, for the overall "better off" score
    caution: float = 3.0
    patience: float = .97
    support_floor: float = .25     # help from family if money runs out, as a share of normal spending
    legacy_weight: float = 2.0     # value placed on money left to family (0 = none)
    # run settings
    futures: int = 5000
    pool: int = 1000               # couples joining the insurer's group
    start_year: int = 2026
    seed: int = 7
    random: bool = True            # False = one average path, nobody deviates from expected

# Pass marks. The numbers were set before any results. The customer comparison was changed afterwards:
# the first version counted emergencies, inflation gaps and a retiree who re-plans spending every year (see `python run.py full`).
# The headline now compares the same money, drawing the same income.
MARKS = dict(run_out_cut=.50, margin=.15, loss_chance=.10, pays_all=.99)

# The agreed solution. checks.py fails if any of these are altered in Inputs.
SOLUTION = dict(contribution=5000, step_up=.05, emergency_share=.20, pension_rise=.05, contribution_fee=.03, fund_fee=.0125, cover_margin=.30, pension_margin=.010)

STRESS = {'Base case': {}, 'Shares fall 40% in the first year of retirement': dict(first_year_fall=.40), 'Long-run bond yields of 5%': dict(bond_yield=.05),
          'Inflation averages 7%': dict(inflation=.07), 'Everyone lives longer (death rates fall 2% a year)': dict(improvement=.02),
          '30% more customers leave': dict(leave_scale=1.3), 'Insurer costs 20% higher': dict(cost_scale=1.2)}
