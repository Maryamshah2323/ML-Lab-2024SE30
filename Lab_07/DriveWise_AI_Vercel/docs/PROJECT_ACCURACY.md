# DriveWise AI — Dataset and model notes

## Source material used

- `ML_Lab06_Multiple_Linear_Regression.ipynb` — supplied Lab 06 notebook.
- `Lab07_making_a_model_useable.pptx` — supplied Lab 07 presentation.
- `pakistan_used_cars_clean.csv` — supplied cleaned Pakistan used-car dataset.

## Reproduced Lab 06 preparation

1. Numeric conversion is applied to `Price`, `Year`, and `KMs Driven`.
2. Because the source `Price` values are in rupees, they are divided by 100,000 to obtain lakh PKR.
3. `Age = 2020 - Year` and `KM_k = KMs Driven / 1000`, following the notebook.
4. Rows missing the model, price, year, odometer, or fuel value are removed; non-positive price/odometer rows are removed.
5. The six named labels in Lab 06 are filtered to years 2005–2018, Petrol/CNG, and Cash transaction rows.
6. The same 80/20 split and `random_state=42` are used for evaluation.
7. The saved scikit-learn Pipeline applies the same numeric features (`Age`, `KM_k`, `CNG`) and model one-hot columns before Linear Regression.

## Actual filtered data and model results

- Source CSV rows: 20,484.
- Rows after Lab 06 preparation and six-model filters: 3,664.
- Training rows: 2,931.
- Test rows: 733.
- Test MAE: 1.0622 lakh PKR.
- Test RMSE: 1.4954 lakh PKR.
- Test R²: 0.9123.
- Year range represented: 2005–2018.
- Odometer range represented: 100–1,000,000 km.
- Fuel labels represented: Petrol and CNG.

### Models with exact filtered training examples

| Model | Brand | Filtered rows |
|---|---|---:|
| Mehran VXR | Suzuki | 446 |
| Alto | Suzuki | 1,027 |
| Cultus VXR | Suzuki | 1,151 |
| City IVTEC | Honda | 295 |
| Corolla GLI | Toyota | 745 |

The `Civic` label appears in the Lab 06 model list, but there are no exact `Civic` rows after the notebook's year, fuel, and cash filters. Similar labels such as `Civic VTi` are not silently renamed to `Civic`. Following the Lab 07 slide that says not to imply reliability when the data has no support, Civic is shown as unavailable rather than receiving a misleading prediction. The Honda Civic 2014 / 85,000 km example in the presentation illustrates the API message shape; it does not establish that the filtered dataset supports that exact model label.

## One source-notebook inconsistency

The Lab 06 notebook's explanatory markdown says Alto is the one-hot baseline. However, its executable code defines category order as `Mehran VXR` first and then calls `pd.get_dummies(..., drop_first=True)`. Therefore, the executable code makes **Mehran VXR** the reference category. The saved feature builder follows the executable code, not the contradictory markdown sentence. This is recorded here so the choice is transparent.

## Important limitations

- Prices are historical dataset prices, not current listings or a live market feed.
- The held-out MAE is a typical test error across the test sample; it is not an individual prediction interval or confidence guarantee.
- Some odometer values are unusually high. Inputs above 300,000 km receive an extra caution message.
- Missing features such as condition, city, trim/variant, and listing date can affect actual prices but are not model inputs in the supplied Lab 06 notebook.
- A model prediction should be treated as an educational estimate, not as a guaranteed selling or purchase price.
