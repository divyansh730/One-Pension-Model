# One Pension simulation

Tests whether One Pension works for the customer and for the insurer, on the same random futures.

## Run it
Needs Python 3 and numpy (`pip install numpy`). In this folder:

    python run.py             # main results
    python run.py full        # every comparison, including the tougher ones
    python run.py stress      # stress tests
    python checks.py          # checks the calculations and that the product terms are unchanged

## The website
`index.html` is the interactive page. It runs these same Python files in the visitor's browser, so there is no server to look after.

**Put it online with GitHub Pages**
1. Create a public repository and upload every file in this folder to its top level.
2. Open Settings, then Pages. Choose "Deploy from a branch", the `main` branch and the `/ (root)` folder.
3. After a minute or two, the page is at `https://YOUR-NAME.github.io/YOUR-REPO/`. Its GitHub button finds this repository by itself.

If you host it anywhere else, set `REPO_URL` near the top of the script in `site_template.html`, then rebuild.

**After changing any .py file or the template,** run `python build_site.py` and upload the new `index.html` too.

## Files
- `web.py`: passes settings from the page to the model and the results back; no modelling of its own
- `site_template.html` and `build_site.py`: the page's design, and the script that builds `index.html`
- `inputs.py`: every assumption and all published data, with sources. **Change numbers here.**
- `model.py`: the simulation, in seven short steps
- `run.py`: prints the results
- `checks.py`: 15 checks

## How it works
1. **World:** random share returns (real Nifty years, reshuffled), bond yields, inflation, and how fast lifespans improve
2. **Lifespans:** official Indian death rate tables, adjusted for people living longer over time
3. **Saving years:** contributions, fees and the death cover charge, from joining to 60
4. **Customer:** the pension against the same money in a self-managed fund paying the same income. `full` adds emergencies, actual inflation, a retiree who re-plans every year, and a fixed annuity
5. **Insurer:** a group of couples followed from joining to the last pension
6. **People who leave early**
7. **Verdict:** the pass-mark numbers were set before any results. The customer comparison was later changed to like for like (same money, same income)

## What it leaves out
- Income tax on pensions and fund gains
- People who stop paying but leave their money invested; the model assumes they take it out
- Buying behaviour: it can't show whether people would choose the product
- Insurer costs are assumptions, because insurers don't publish them by product
