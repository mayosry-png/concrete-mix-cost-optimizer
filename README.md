# Concrete Mix Cost Optimizer

A specification says 30 MPa at 28 days. In this dataset, the mixes that actually
delivered 30 MPa cost a median of **94.53 USD per m³** of materials. The cheapest
tested mix that clears 30 MPa costs **63.70 USD**, 32.6% less, and it is a mix someone
already cast and tested.

This repository does that properly: a strength model validated on mix designs it has
never seen, a documented price sheet, an optimizer that picks the cheapest mix clearing
a target, and a measurement of how often those picks actually held.

**Held-out reliability of the pick** (mix designs the model never saw, 419 records):
92.0% of the picks held at a 30 MPa target with no safety margin, 98.5% with a 5 MPa
margin. At 45 MPa and above the data cannot promise 95% at any margin up to 7 MPa.

---

## The decision this supports

A ready-mix producer or a site QC engineer chooses a mix before a single test result
exists. Cement is the expensive ingredient and it is also the strength driver, so the
question is not "what is the strongest mix" but "what is the cheapest mix that will
still pass". Getting that wrong in the cheap direction means a failed 28-day break and
a repair; getting it wrong in the safe direction means paying for cement nobody needed.

Two things make this more than a spreadsheet exercise:

1. Strength is only known at 28 days, so any decision rests on a prediction.
2. A prediction has error, and picking the cheapest mix that *just* clears the target
   is exactly the case where that error bites. The margin is the decision.

## Data

**Lab data.** UCI Machine Learning Repository, *Concrete Compressive Strength*, donated
by Prof. I-Cheng Yeh (Chung-Hua University, Taiwan). 1030 lab records, 25 byte-identical
duplicates removed, leaving **1005 records across 428 distinct mix designs**, 419 of them
tested at 28 days. Mean strength 35.25 MPa. The untouched original file is kept at
`data/raw/Concrete_Data.xls`.

**Prices.** `data/prices/unit_prices_us_2024.csv`. Every row carries its source and a
flag saying whether it is a published statistic or a stated assumption:

| Component | USD/kg | Basis | Source |
|---|---|---|---|
| Cement | 0.1600 | US average mill value, 2024 est. | USGS Mineral Commodity Summaries 2025, Cement |
| Slag (GGBFS) | 0.0380 | US average unit value, 2024 est. | USGS MCS 2025, Iron and Steel Slag |
| Fly ash | 0.1250 | market price, Dec 2024 (**assumption**) | IMARC commentary, not an official statistic |
| Water | 0.0020 | **assumption** | batching water at about 2 USD/m³ |
| Superplasticizer | 1.2000 | **assumption** | polycarboxylate at 1.2 USD/kg as supplied |
| Coarse aggregate | 0.0175 | US average unit value, 2024 est. | USGS MCS 2025, Crushed Stone |
| Fine aggregate | 0.0139 | US average unit value, 2024 est. | USGS MCS 2025, Construction Sand and Gravel |

Prices are national averages at the plant, before haul. A real quote differs by region,
volume and season, which is why the sheet is a CSV you can replace: `cost.load_prices(path)`
takes any file with the same columns.

Material cost of the mixes in this dataset runs from **51.13** to **146.47 USD per m³**,
median **88.09**.

## Method

1. **Clean and tag** (`concrete_optimizer/data.py`). Column names normalised, every
   column checked against a physically plausible range, exact duplicates dropped, and
   each distinct mix design given a `mix_id` so the same mix can be followed across ages.
   If the file changes shape the pipeline stops instead of training on nonsense.
2. **Model strength** (`features.py`, `model.py`). Binder ratios a technologist would
   recognise (water/binder, water/cement, SCM fraction, aggregate/binder, paste fraction,
   superplasticizer per kg of binder, log age) feeding a gradient-boosted model.
   Validation is **GroupKFold grouped by mix design**, so a mix never appears on both
   sides of a split. Three baselines for scale.
3. **Price each mix** (`cost.py`). Cost per m³ is the sum of component mass times unit
   price. Nothing else: no batching, haul, labour or testing.
4. **Optimize** (`optimize.py`). Two candidate pools: the **real mixes** actually tested
   at 28 days, and a **synthetic search** over the component ranges the data covers under
   ordinary practice constraints (binder 250-700 kg/m³, water/binder 0.30-0.70,
   superplasticizer ≤3% of binder, total aggregate 1400-2200 kg/m³). For a target and a
   margin, pick the cheapest candidate whose predicted strength clears `target + margin`.
5. **Check the decision** (`evaluate.py`). On grouped out-of-fold predictions, ask what
   share of the mixes the model says will clear the target actually did, and what the
   cheapest of them cost. Then run the decision fold by fold and check the pick's
   measured strength.

## Results

### The strength model

| Model | Grouped CV RMSE (MPa) | CV MAE | CV R² |
|---|---|---|---|
| `dummy_mean` | 16.29 ± 0.36 | 13.16 | -0.005 |
| `ridge_engineered` | 7.06 ± 0.61 | 5.48 | 0.810 |
| `random_forest` | 5.47 ± 0.47 | 3.88 | 0.885 |
| **`gradient_boosting`** | **5.19 ± 0.43** | **3.58** | **0.897** |

On the 419 held-out 28-day records: RMSE 5.52 MPa, MAE 3.66 MPa, R² 0.853.

![Held-out parity](reports/figures/05_parity_heldout.png)

### Cheapest mix per target (5 MPa margin, tested mixes only)

| Target | Recommended mix | Cost USD/m³ | Median mix that met it | Saving | Predicted | Measured |
|---|---|---|---|---|---|---|
| 20 MPa | M006 | 57.16 | 89.52 | 36.1% | 26.7 | 27.9 |
| 25 MPa | M093 | 61.70 | 90.70 | 32.0% | 32.1 | 33.7 |
| 30 MPa | M139 | 63.70 | 94.53 | 32.6% | 37.4 | 40.9 |
| 35 MPa | M150 | 69.19 | 96.58 | 28.4% | 45.2 | 49.3 |
| 40 MPa | M150 | 69.19 | 99.44 | 30.4% | 45.2 | 49.3 |
| 45 MPa | M315 | 89.53 | 103.74 | 13.7% | 55.9 | 57.2 |
| 50 MPa | M315 | 89.53 | 110.27 | 18.8% | 55.9 | 57.2 |

The recommendation table comes from the model fitted on all 1005 records. The
reliability numbers below come from the fold models, so the mix chosen inside a fold can
differ from the one in this table. Adjacent targets sometimes land on the same mix
because 417 tested mixes is a coarse grid.

![Cost against strength](reports/figures/01_cost_vs_strength.png)

Cement is still the money: 41 to 52 USD of every recommended cubic metre, and about half
the total cost at the high targets.

![Cost breakdown](reports/figures/04_cost_breakdown.png)

### Does the cheap pick actually hold?

This is the part that decides whether the tool is usable. On the 419 held-out 28-day
records, of the mixes the model said would clear a target, this share really did:

| Target | No margin | Cheapest pick | 5 MPa margin | Cheapest pick | Cost of the margin |
|---|---|---|---|---|---|
| 20 MPa | 97.9% | 52.13 | 100.0% | 57.16 | +5.03 |
| 25 MPa | 93.3% | 57.16 | 98.3% | 61.70 | +4.54 |
| 30 MPa | 92.0% | 61.70 | 98.5% | 68.27 | +6.57 |
| 35 MPa | 88.8% | 68.27 | 96.4% | 75.95 | +7.68 |
| 40 MPa | 86.1% | 75.95 | 93.0% | 81.41 | +5.46 |
| 45 MPa | 79.0% | 81.41 | 89.6% | 85.43 | +4.02 |
| 50 MPa | 85.1% | 85.43 | 90.0% | 89.53 | +4.10 |

Read the 30 MPa row: skipping the margin saves 6.57 USD per m³ and gets you a mix that
fails its target about once in twelve. The margin is cheap insurance up to about 35 MPa
and gets expensive, and less effective, above 40.

![Reliability against margin](reports/figures/02_precision_vs_margin.png)

The reason the margin has to grow with the target: the model is optimistic where strength
is high. Mean residual per 10 MPa band runs +1.2 MPa at the weak end and -14.5 MPa above
75 MPa, so the safe margin at 45 MPa is not the safe margin at 25 MPa.

![Residuals](reports/figures/06_residuals.png)

The smallest margin in the tested grid that reaches 95%: 0 MPa at 20 MPa target, 2 MPa at
25, 30 and 35, 7 MPa at 40. At 45 and 50 MPa no margin up to 7 MPa reaches 95% (best
91.8% and 91.7%). That margin is selected on the same held-out predictions it is measured
on, so treat 95% as a design target, not a guarantee.

The decision was also run fold by fold, picking inside each held-out fold and checking the
pick's measured strength: 5 decisions per target per margin. It agrees in direction and is
noisier, as five decisions must be. At 40 MPa, 1 of 5 picks held with no margin, 3 of 5
with a 5 MPa margin. Full table in `reports/policy_simulation.csv`.

![Cost of target](reports/figures/03_cost_of_target.png)

### The search pool is cheaper and not trustworthy yet

Searching the mix space instead of the tested mixes finds mixes 12 to 20% cheaper
(54.68 USD at a 30 MPa target against 63.70 for the best tested mix). They are not
headline numbers, for a measurable reason: they sit **2.2 to 3.4 standard deviations**
from the nearest mix anyone ever tested, and only **3 of 417** tested 28-day mixes have
cement below 120 kg/m³ while the search picks sit at 105. A model asked to price a mix
nobody has ever cast is guessing with confidence, so those candidates are reported as a
trial list, not as recommendations.

## What the numbers do not say

- **Only strength.** No workability, setting time, bleed, shrinkage, durability, sulfate
  or chloride resistance, pumpability, or finishability. A cheap mix that cannot be
  placed is not cheap.
- **Lab data from one source.** Yeh's mixes are lab-cast and lab-cured. Site curing,
  admixture brands, cement source and aggregate grading all move strength by more than
  the model's error.
- **The dataset's own noise floor.** Two mix designs were tested twice at 28 days with
  the same components: 62.9 against 59.5 MPa, and 44.4 against 51.0 MPa. Repeat-test
  scatter of 3 to 7 MPa is the same size as the model's 5.5 MPa error, so do not read
  the last megapascal of any prediction.
- **Prices are national averages, materials only.** No haul, batching, labour, testing,
  waste or overhead. A local quote can reorder the recommendations; the sheet is editable
  for that reason.
- **Two prices are assumptions.** Fly ash, water and superplasticizer are flagged in the
  sheet. Cement and aggregates dominate the total, so the ranking is fairly stable, but
  a plant paying triple for fly ash would see different picks.
- **Optimization is only as good as the model's coverage.** The tested-mix pool is the
  defensible set. Anything from the search pool needs a trial batch.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/01_prepare_data.py    # validate, clean, tag mix designs
python scripts/02_train_model.py     # grouped CV, fit, save models/strength_model.joblib
python scripts/03_optimize.py        # recommendations, reliability, policy simulation
python scripts/04_figures.py         # reports/figures/*.png
pytest -q                            # 26 tests on data, cost, optimizer and validation
```

The notebook `notebooks/01_analysis.ipynb` walks through the same steps with the figures
inline and the reasoning written out. It runs against the package, so it cannot drift
from the pipeline.

## Repository layout

```
concrete_optimizer/     package: data, features, model, cost, optimize, evaluate
scripts/                four numbered pipeline steps
notebooks/              executed analysis notebook
data/raw/               untouched UCI spreadsheet
data/prices/            unit price sheet with sources and assumption flags
data/processed/         cleaned frame written by step 1
models/                 fitted model artifact (regenerated by step 2)
reports/                metrics, tables and figures quoted in this README
tests/                  data validation, cost arithmetic, optimizer and leakage checks
```

## Credit

Data: I-Cheng Yeh, *Modeling of strength of high-performance concrete using artificial
neural networks*, Cement and Concrete Research 28(12), 1998, distributed by the UCI
Machine Learning Repository. Prices: USGS Mineral Commodity Summaries 2025 and the
sources listed in the price sheet.

## 🇪🇬 شرح بالعربي

<div dir="rtl">

<p>المواصفة تطلب 30 MPa. أنهي خلطة نصبّها؟ المشروع ده يسعّر كل خلطة من أسعار وحدة منشورة، ويستخدم موديل المقاومة يختار أرخص خلطة تحقق الهدف، وبعد كده يقيس كام مرة القرار ده صمد على خلطات النموذج ما شافهاش.</p>

<p>الأرقام عند هدف 30 MPa: أرخص خلطة متجرّبة تحقق الهدف بتكلفة <strong>63.70 USD/m³</strong> مقابل وسيط <strong>94.53</strong> للخلطات اللي حققته فعلاً، أي أقل بـ<strong>32.6%</strong>. الاختيار صمد <strong>92.0%</strong> من المرات من غير هامش أمان، و<strong>98.5%</strong> بهامش 5 MPa بتكلفة 6.57 USD/m³.</p>

<p>الحدود: الأسعار متوسطات أمريكية عند المحطة وللمواد فقط، والـREADME بيحدد أي مكونات افتراضات مش إحصاءات منشورة. وفوق 45 MPa البيانات ما تضمنش 95% بأي هامش لحد 7 MPa، والمستودع بيقول كده بصراحة بدل ما يوعد بحاجة مش مضمونة.</p>

</div>
