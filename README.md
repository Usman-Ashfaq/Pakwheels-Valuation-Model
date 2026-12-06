# 🚗 PakWheels Car Price Predictor

A Data Science mini project (CS4048) that predicts the asking price of used cars in Pakistan using PakWheels data.

---

## 🎯 What this project does

Sellers on PakWheels post ads with a price they hope to get. But is that price fair? This project builds a machine learning model that looks at a car's details and estimates a reasonable asking price.

Think of it as a "price checker" for used cars.

---

## 📊 Dataset

The file is `pakwheels.csv` with **89,956 ads** and 17 columns:

- `ad_url` – link to the ad
- `title` – ad headline (make, model, variant, year)
- `location` – where the car is listed
- `model_year` – year of manufacture
- `price` – asking price (text like "PKR 16.5 lacs")
- `mileage` – distance driven ("100,000 km")
- `engine_type` – fuel type
- `transmission` – automatic or manual
- `registered_in` – city of registration
- `color` – exterior color
- `assembly` – local or imported
- `engine_capacity` – engine size ("1800 cc")
- `body_type` – sedan, hatchback, SUV, etc.
- `ad_last_updated` – date the ad was refreshed
- `car_features` – list of features (one per line)
- `description` – free text from the seller

The data is messy because thousands of different sellers wrote it, not a database.

---

## 🧹 What the notebook does

**Part A – Explore and clean**
- Convert `price` text to rupees (1 lac = 100,000; 1 crore = 10,000,000).
- Convert `mileage` and `engine_capacity` to numbers.
- Extract `make` and `make_model` from the ad URL.
- Recover missing `model_year` from the title/URL (2,507 missing → 2 left).
- Split `location` into city and province.
- Remove untrustworthy ads: "Call for price", duplicates, prices under PKR 100k, and prices more than 4× off the make/model/year median.
- Fill missing `body_type` and `engine_type` using the most common value for that model.
- **Result: 88,385 clean ads kept out of 89,956.**

**Part B – Understand price**
- Price is heavily skewed, so we model **log(price)**.
- Age is the strongest driver (Spearman −0.69), then engine cc (+0.56), then mileage (−0.41).
- Effects differ by body type and make (SUVs lose value faster with km than crossovers).
- `model_year` and `age` are identical (corr −1.00), so only `age` is kept.

**Part C – Use the list and text columns**
- 24 equipment flags from `car_features` (AC, power steering, etc.).
- 11 keyword flags from the description (genuine, first owner, accident-free, CNG, urgent, etc.).
- Variant extracted from the title.
- **Leakage check:** 0.4% of ads write their own price in the description, so those numbers are NOT used as features.

**Part D – Build and judge models**
- 80/20 train–test split (`random_state=42`).
- All models trained on `log(price)` and evaluated with median % error, MAPE, % within ±15%, and R².
- Feature-group ablation showed make/model gives the biggest gain; equipment and description keywords did **not** help.
- Six models compared: Linear, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting.
- Final choice validated with 3-fold CV and 4 extra random splits.

**Part E – Interpret**
- Age and engine size carry most of the signal.
- Mileage, colour, fuel type and description keywords add very little once age is known.
- Model-implied depreciation curves for Corolla, Civic and Alto are plotted.

---

## 🏆 Results (hold-out test set, 17,677 ads)

| Model | R² (log) | Median error | Within ±15% |
|---|---|---|---|
| **Gradient Boosting (final)** | **0.969** | **5.8%** | **82.0%** |
| Random Forest | 0.961 | 6.1% | 80.0% |
| Decision Tree | 0.947 | 7.4% | 75.3% |
| Linear Regression | 0.944 | 8.1% | 73.9% |
| Ridge | 0.944 | 8.1% | 73.9% |
| Lasso | 0.932 | 9.7% | 67.2% |

**Final model in one line:** median error 5.8%, 82% of predictions within ±15%, average rupee error ≈ PKR 280,000.

**Stability check:**
- 3-fold CV → median error 5.84% ± 0.03
- 4 more random splits → median error 5.77% ± 0.07

So the score is stable, not a lucky split.

---

## ⚠️ Where the model struggles

- **Cheap cars** (lowest price band): median error ~9.9%.
- **Expensive cars** (top bands): median error ~4.4–4.6% — more accurate.
- **Rare makes:** Mercedes-Benz (~16%), Mitsubishi (~13%), Nissan (~10%), Daihatsu (~9%).
- **Common makes:** Kia (~3.4%), Hyundai (~4.4%), Honda (~5.0%).
- **Unknown body type** (~18%) and **station wagons** (~12%) are also weak.

---

## 🛠️ Tools used

- Python
- NumPy, Pandas (data handling)
- Matplotlib, Seaborn (charts)
- Scikit-learn (models, preprocessing, validation)

---

## 📁 Files in this repository

| File | What it contains |
|---|---|
| `pakwheels.csv` | The dataset |
| `Pakwheels car predictor.ipynb` | Full workflow: cleaning, EDA, modeling, evaluation |
| `report.pdf` | Short 1–2 page summary |
| `model_comparison.csv` | Scores of all six models |
| `results.json` | Saved metrics and tables |
| `figs/` | Saved charts (distributions, relations, ablation, errors, importance, depreciation) |
| `README.md` | This file |

---

## ▶️ How to run

1. Install the libraries:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn
2. Put pakwheels.csv in the same folder as the notebook.
3. Open and run:
   jupyter notebook "Pakwheels car predictor.ipynb"
4.Run all cells top to bottom. The notebook creates the figs/ folder, model_comparison.csv and results.json automatically.
