# f1-lap-time

Predicting Formula 1 lap times from tyre compound, tyre age, lap number and driver, and pulling a tyre degradation curve out of the model.

## The data

The 2024 Bahrain Grand Prix, loaded from the OpenF1 API (https://openf1.org). I joined each lap (`laps`) to its tyre stint (`stints`) and calculated tyre age as `lap_number − lap_start + tyre_age_at_start`. That gives **1,129 laps** from 20 drivers. Only soft and hard tyres were used in this race.

## Task

**Regression:** predict `lap_duration` (seconds) from driver, compound, tyre age and lap number. Lap number stands in for fuel, since every car starts full and burns at roughly the same rate, so later laps mean a lighter car.

**Leakage rule:** the model should predict a lap *before* it is driven, so it may only use information a team would have on the pit wall as the car crosses the start line, such as who is driving, which tyre, how old it is, and which lap of the race it is. Anything measured *during* the lap is off limits.

## Which laps I excluded

- Lap 1, because it isn't a normal racing lap.

- Out-laps, which are flagged in the data as `is_pit_out_lap`, because they are slow.

- In-laps, because they are slow. There is no column for these, so I flagged the lap before every out-lap using `groupby` and `shift(-1)`.

That left **1,024 clean laps**. A bug I faced in the beginning was that my first filter let about 40 in-laps through, because the in-lap column had become a mixed type after `shift`, and `~` didn't flip it. I only noticed because the slowest "clean" lap was still 161 s. After converting it with `.astype(bool)` it was fixed.

## Split the data

A random 80/20 split of the clean laps. Neighbouring laps of the same driver can land on both sides of the split, which probably makes the test score a little optimistic. With more races, I would split by race instead.

## Results

The baseline predicts each driver's median lap time: **MAE 0.90 s** (measured on all clean laps).

| Model | Test MAE (s) |
|---|---|
| Baseline (driver median) | 0.90 |
| Linear regression | 0.298 |
| Linear + soft × tyre age | 0.296 |
| Linear + soft × tyre age + tyre age² | **0.291** |
| Random forest (100 trees) | 0.331 |
| XGBoost (defaults) | 0.340 |
| XGBoost (depth 2, learning rate 0.05, 500 trees) | 0.344 |

The linear model beat both tree models, even after tuning XGBoost.

What the linear model learned:

| Effect | Value |
|---|---|
| Tyre wear, hard | +0.113 s per lap of age |
| Tyre wear, soft | +0.130 s per lap of age |
| Fuel burn | −0.070 s per lap |
| Fresh soft vs fresh hard | −0.044 s |

As a check, every driver coefficient is positive relative to driver 1 (Verstappen), and the next two are 11 (Pérez, +0.36 s) and 55 (Sainz, +0.52 s), which was the actual podium. The model found that from lap times alone.

## The degradation curve

![Tyre degradation curve](degradation_curve.png)

The curve shows that soft tyres wear faster than hard tyres. The soft line stops at 20 laps because no soft stint went longer. Adding tyre age² gave a positive coefficient, so wear speeds up slightly with age (about 0.09 s/lap when fresh, about 0.13 s/lap at 20 laps).

## What the models get wrong

![Residuals by tyre age](residuals.png)


✍️ **Residuals.** The spread is wider for young tyres (traffic after pit stops and early in the race).

**Confounding** The model says a fresh soft is only 0.04 s faster than a fresh hard, but the real gap is bigger. Most soft laps happened at the start of the race, when cars are heavy with fuel and stuck in traffic. The model can't tell the tyre apart from those conditions, so it basically blames the softs for some of that slowness.

**No fully worn-out tyres in the data** Teams pit before the tyres wear out completely. So the data has no laps on worn-out tyres, and the model can't learn about something it never sees.

**Residuals** The errors are biggest for new tyres. Those laps often come right after a pit stop or early in the race, when cars are in traffic, and the model knows nothing about traffic.

## What I would do differently

One race is a small dataset. With a full season, I would split by race, see whether the soft gap becomes realistic, and check whether XGBoost catches up once the patterns get messier.
