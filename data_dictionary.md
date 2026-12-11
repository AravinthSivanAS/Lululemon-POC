# Data Dictionary - `weekly_sales_forecasting.csv`

Synthetic weekly retail sales for a forecasting proof of concept. **Grain: Week x Store x Master Style.** Each series holds only its assigned history: the most recent N consecutive Monday weeks ending on 2026-12-28 (33,650 rows = 39 styles x 5 stores x 156 weeks + 9 limited-history styles x 5 stores x 9-130 weeks). Null values are written as empty cells.

> The data is entirely synthetic. Product names are illustrative; the hierarchy is not lululemon's internal classification.


## A. Time & calendar

| Column | Type | Description | Possible values / notes |
|---|---|---|---|
| `week_start_date` | date (YYYY-MM-DD) | Monday that starts the week (Mon-Sun). Each series is its most recent N consecutive weeks. | Mondays from 2024-01-08 to 2026-12-28; every series ends on 2026-12-28. |
| `year` | int | Calendar year of week_start_date. | 2024-2026. |
| `month` | int | Calendar month of week_start_date. | 1-12. |
| `week_of_year` | int | ISO-8601 week number of week_start_date. | 1-53. Note: 2024-12-30 is ISO week 1 although `year` = 2024. |
| `quarter` | int | Calendar quarter of week_start_date. | 1-4. |
| `season` | string | Meteorological season from the month of week_start_date. | Winter (Dec-Feb), Spring (Mar-May), Summer (Jun-Aug), Fall (Sep-Nov). |
| `holiday_flag` | int | 1 if the Mon-Sun week contains a modelled US holiday/retail event. | 0/1. |
| `holiday_name` | string, nullable | Holiday name(s) in that week; several joined with ' / '. | New Year's Day, Valentine's Day, Presidents' Day, Mother's Day, Memorial Day, Father's Day, Independence Day, Labor Day, Thanksgiving / Black Friday, Cyber Monday, Christmas. Null if none. |

## B. Product hierarchy

| Column | Type | Description | Possible values / notes |
|---|---|---|---|
| `division_id` | string | Unique division identifier. | DV01-DV02. |
| `division_name` | string | Division name. | Women, Men. |
| `department_id` | string | Unique department identifier. | DP01-DP04. |
| `department_name` | string | Department name. | Women's Apparel, Women's Accessories, Men's Apparel, Men's Accessories. |
| `class_id` | string | Unique class identifier. | CL01-CL08. |
| `class_name` | string | Class name (unique). | e.g. Women's Bottoms, Men's Outerwear. |
| `subclass_id` | string | Unique subclass identifier. | SC01-SC16. |
| `subclass_name` | string | Subclass name (unique). | e.g. Leggings, Men's Shorts, Women's Jackets. |
| `master_style_id` | string | Unique master-style identifier. | MS001-MS048. |
| `master_style_name` | string | Illustrative master-style name (synthetic). | 48 names, 3 per subclass. |

## C. Product attributes & lifecycle

| Column | Type | Description | Possible values / notes |
|---|---|---|---|
| `launch_date` | date | Original (global) product launch Monday. Constant per style. Equals the first record date for new launches; earlier for established products with limited data. | 2019-2026. |
| `product_age_weeks` | int, nullable | Whole weeks between launch_date and week_start_date (age as of that week, not today). | >= 0. |
| `lifecycle_status` | string | Product-level lifecycle stage in that week (same for all stores). | Active (age < 26 wks); Mature; Declining (styles in sustained decline). Pre-launch and Discontinued are defined but do not occur: series only contain weeks inside the selling window. |
| `eligibility_start_date` | date | First date the style may be sold in this store: max(launch_date, store opening). Never later than the series' first record. | Constant per Store x Style. |
| `eligibility_end_date` | date, nullable | Last selling day (Sunday) in this store. Null = open-ended (still sold). | NULL for every series in this version (all series end on the common final date). |
| `product_eligible_flag` | int | 1 if the store is open and the whole week lies inside the eligibility window. | 0/1. |

## D. Store attributes

| Column | Type | Description | Possible values / notes |
|---|---|---|---|
| `store_id` | string | Unique store identifier. | ST01-ST05. |
| `store_name` | string | Synthetic store name. |  |
| `city` | string | Store city. | New York, Los Angeles, Chicago, Miami, Seattle. |
| `state` | string | US state (2-letter). | NY, CA, IL, FL, WA. |
| `region` | string | Geographic region. | Northeast, West, Midwest, South. |
| `store_type` | string | Physical store format. | Flagship, Mall, Street, Lifestyle Center. |
| `store_size_sqft` | int | Store size in square feet. |  |
| `store_open_date` | date | Store opening date (all five stores opened before the history window). |  |

## E. Sales & pricing

| Column | Type | Description | Possible values / notes |
|---|---|---|---|
| `units_sold` | int, nullable | Recorded weekly units sold - the primary forecasting target. NULL on Missing weeks. 0 = genuine zero (if stockout_flag = 0). Capped by inventory when stockout_flag = 1. | >= 0. |
| `regular_price` | float (USD) | Regular list price in effect that week (a few styles take a +6% increase on 2025-07-07). Populated on every row (product attribute). |  |
| `selling_price` | float (USD), nullable | Average effective selling price = regular_price x (1 - discount_pct/100), rounded to cents. Populated whenever the product is eligible (also for Missing weeks); null otherwise. | <= regular_price. |
| `sales_revenue` | float (USD), nullable | units_sold x selling_price (rounded to cents). Null whenever units_sold is null. |  |
| `planned_sales_units` | int, nullable | Business plan for weekly units, built from planner-visible information only (never from realised sales). Provided for every eligible week, including Missing weeks; null when not eligible. | >= 0. |
| `planned_sales_revenue` | float (USD), nullable | planned_sales_units x regular_price x (1 - planned discount). |  |

## F. Inventory & availability

| Column | Type | Description | Possible values / notes |
|---|---|---|---|
| `opening_inventory` | int, nullable | On-hand units at the start of the week. Equals the previous week's closing_inventory (0 for the first eligible week of a launch). NULL on Missing weeks. | >= 0. |
| `received_inventory` | int, nullable | Units received during the week (available to sell that week). NULL on Missing weeks. | >= 0. |
| `closing_inventory` | int, nullable | opening + received - units sold. NULL on Missing weeks. | >= 0. |
| `stockout_flag` | int, nullable | 1 if demand exceeded available stock (or stock was zero) so sales were constrained. | 0/1; NULL on Missing weeks. |
| `stockout_days` | int, nullable | Days of the week the product was unavailable. If demand D > available A: 7 - floor(7*A/D); 7 if A = 0. | 0-7; NULL on Missing weeks. |
| `availability_pct` | float, nullable | (7 - stockout_days) / 7 x 100. | 0-100; NULL on Missing weeks. |

## G. Promotions, markdowns & events

| Column | Type | Description | Possible values / notes |
|---|---|---|---|
| `promotion_flag` | int | 1 if a promotion was active (0 on non-eligible rows). | 0/1. |
| `promotion_type` | string, nullable | Promotion type. | Member Exclusive Offer, Seasonal Promotion, Bundle & Save, Free Gift With Purchase (no price cut), Holiday Gift Event. |
| `markdown_flag` | int | 1 if a markdown was active (clearance, end-of-life staging, spot markdown). | 0/1. |
| `discount_pct` | float, nullable | Effective % reduction vs regular price (promo and markdown combine multiplicatively, capped at 60%). | 0-60; null when not eligible. |
| `event_flag` | int | 1 if a one-off event affected the store/style that week (eligible rows only). | 0/1. |
| `event_name` | string, nullable | One-off event name(s). | Winter Storm Closure, Hurricane Closure, NYC Marathon Pop-Up, Store Remodel, Ambassador Drop, Heat Wave, Brand Anniversary Event, Limited Collab Drop, Local Run Club Launch. |

## H. Data quality & series

| Column | Type | Description | Possible values / notes |
|---|---|---|---|
| `series_id` | string | Store x Master Style key: `<store_id>_<master_style_id>`. | 240 series. |
| `missing_data_flag` | int | 1 if the sales observation is unavailable (units_sold NULL). All missing weeks are unrecoverable. | 0/1. |
| `data_status` | string | Row status. | Observed; Missing (sales, revenue, inventory and stockout fields all NULL). Not Eligible and Store Not Open are defined but unused in this version. |

## Row statuses (`data_status`)

| Status | units_sold | missing_data_flag | inventory / stockout fields | Meaning |
|---|---|---|---|---|
| Observed | value (>= 0) | 0 | populated | Normal recorded week. 0 units with stockout_flag = 0 is a **genuine zero**. stockout_flag = 1 means recorded sales are inventory-constrained. |
| Missing | NULL | 1 | all NULL | Sales observation unavailable and **unrecoverable** (revenue, opening / received / closing inventory, stockout flag / days and availability are NULL too). The week still has a row; calendar, hierarchy, store, price and plan fields stay populated. |
| Not Eligible | NULL | 0 | NULL | Defined but not used in this version (series contain no rows outside their history). |
| Store Not Open | NULL | 0 | NULL | Defined but not used in this version (all stores opened before the first week). |

## Historical-duration design

| Weeks per store | Master styles | Series | Rows | Start date | Notes |
|---|---|---|---|---|---|
| 156 | 39 | 195 | 30,420 | 2024-01-08 | Established core, no missing sales |
| 130 | 2 | 10 | 1,300 | 2024-07-08 |  |
| 104 | 2 | 10 | 1,040 | 2025-01-06 |  |
| 78 | 1 | 5 | 390 | 2025-07-07 |  |
| 52 | 1 | 5 | 260 | 2026-01-05 |  |
| 26 | 1 | 5 | 130 | 2026-07-06 |  |
| 13 | 1 | 5 | 65 | 2026-10-05 |  |
| 9 | 1 | 5 | 45 | 2026-11-02 |  |

## Generation parameters and assumptions

* **Seed**: 20260101 (numpy `SeedSequence`, six independent streams: structure, promotions, demand, plan, inventory, missing data). Re-running reproduces the file byte-for-byte.
* **Calendar**: every series ends on the common date **2026-12-28** (a Monday). A series with N weeks starts on `2026-12-28 - (N - 1) weeks`; the longest (156 weeks) starts on 2024-01-08. Holidays flag the Mon-Sun week containing the date (the final week contains New Year's Day 2027).
* **Hierarchy**: 2 divisions > 4 departments > 8 classes > 16 subclasses > 48 master styles (3 per subclass); IDs, names and store IDs/names are unchanged from the previous version. Every subclass keeps at least two complete-history styles.
* **Complete-history styles (39)**: established products launched before the history window, sold in all five stores for all 156 weeks, with **no missing sales** (195 series). They carry seasonality, trends, promotions, markdowns and 12 lean-inventory 'stockout-prone' series; genuine zeros occur only for a few low-volume seasonal styles.
* **Limited-history styles (9)**: 130 weeks (styles 9, 30), 104 weeks (27 established since 2022; 18 new launch), 78 weeks (39 established since 2023), 52 weeks (45), 26 weeks (6), 13 weeks (42), 9 weeks (21). Established products (9, 30, 27, 39) have `launch_date` before their first record, so limited data does not imply a new product; new launches have `launch_date` = first record date.
* **Eligibility**: `eligibility_start_date` = max(launch date, store opening) and is never later than the first record. `eligibility_end_date` is NULL for every series (no product is discontinued, since all series end on the common date).
* **Stores**: New York Flagship, Los Angeles Westside, Chicago Downtown, Miami Beachside, Seattle Lakefront. All five opened before the history window, so Seattle's `store_open_date` is 2022-03-07 (changed from 2025-01-06 in the previous version) and the Seattle grand-opening event was removed.
* **Demand model** (units per week, per series): `Poisson( base x store factor x store-by-subclass affinity x store-by-style affinity x seasonality x general annual index x holiday x lifecycle x trend x promo/markdown lift x event multiplier x noise )`. Noise is log-normal AR(1) (rho 0.35) with style-specific volatility; 'variable' styles also have occasional 1.8x spikes. The model runs on the full 156-week grid and rows outside a series' history window are simply not emitted.
* **Seasonality**: summer, winter, gift/Q4 and flat profiles, damped/boosted by store climate; style phase and amplitude jittered. Some styles grow (+15% to +35%/yr) or decline (-25% to -35%/yr from a start date); new products ramp up after launch; some styles fade with age.
* **Promotions**: generated per subclass-week (boosted around holiday weeks), 1-2 weeks long, ~92% store participation, price elasticity 1.25. ~8% of promotions are unknown to the plan.
* **Markdowns**: seasonal clearance (15%-35%) and spot markdowns (frequent on slower-moving or declining styles, rare on others).
* **Plan**: `planned_sales_*` uses planner-visible information only (style/store profile, seasonality, holidays, lifecycle, planned promotions/markdowns, 13-week-lagged trend) plus a persistent series bias (sd 10%) and weekly noise (sd 8%). It uses its own random stream and excludes events and realised noise.
* **Inventory**: order-up-to replenishment from the plan with noisy order quantities (sd 15%), pack-size rounding, 4% delayed receipts and minimum presentation stock for slow sellers. Observed weeks satisfy closing = opening + received - units and opening = previous closing. 15 'stockout-prone' series (12 complete-history, 3 limited-history) run lean (1.1 weeks cover) with 1-2 supply disruptions of 3-6 weeks. Sales = min(demand, opening + received); stockout days = 7 - floor(7 x available / demand).
* **Missing sales**: only styles 9, 39 (all stores) and 30 (New York, Los Angeles, Chicago) carry missing weeks: random single weeks plus consecutive gaps (9: one 3-6 week gap per store; 39: one 3-5 week gap per store; 30: random only). Every missing week is unrecoverable: units, revenue and all six inventory / stockout fields are NULL. Missing weeks are always given a positive, noisy receipt, so neither adjacent-week balances nor the inventory identity can recover the units. The latent true units are never written to the file.
* **Removed column**: `core_product_flag` is not part of this version of the dataset (53 columns); product classification will be defined separately. The generator keeps an internal style-level parameter for demand modelling only; it is not exported.
* **Not included on purpose**: lag features, rolling statistics, contribution percentages, demand correction, eligibility thresholds, imputation, and any model.
