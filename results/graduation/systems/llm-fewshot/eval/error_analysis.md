# Error analysis

| Error type | Count | Share |
|---|---:|---:|
| correct | 5 | 3.9% |
| boundary_error | 0 | 0.0% |
| label_confusion_within_system | 1 | 0.8% |
| label_confusion_across_systems | 0 | 0.0% |
| missed | 77 | 60.2% |
| spurious | 45 | 35.2% |

## Most frequent label confusions (gold -> predicted)

- focus -> force: 1

## Examples: label_confusion_within_system

- `china_62.txt` gold=focus pred=force: ...s applying 'double-standards' they are, **[unquestionably]**, correct. That does not excuse what Chi...

## Examples: missed

- `watch_86.txt` gold=force pred=-: ...uy a 75 year old Bulova, which will run **[another 75 years]**.
- `budget_2.txt` gold=force pred=-: ...record will know that this 'surplus' is **[just another]** of his shell games. He know he can't du...
- `uber_17.txt` gold=force pred=-: ...ent red tape for licenses and making it **[much]** cheaper and easier for those who want t...
- `hillary_19.txt` gold=focus pred=-: ...nted it but didn't need it. Clinton was **[almost]** sociopathic in her lust for it. People ...
- `hillary_100.txt` gold=force pred=-: ...corruptible and naturally groomed to be **[better]** leaders than their male counterparts by...

## Examples: spurious

- `hillary_87.txt` gold=- pred=focus: ...obe and so many other media were really **[nice]** on trump? Get with it. The globe seems ...
- `hillary_87.txt` gold=- pred=force: ... other media were really nice on trump? **[Get]** with it. The globe seems to think we ar...
- `budget_2.txt` gold=- pred=force: **['Don't be fooled by the (surprise!)]** budget surplus'------------------------...
- `budget_2.txt` gold=- pred=focus: ...a competent fiscal manager; just enough **[gullible fools]** to win him re-election.
- `uber_17.txt` gold=- pred=focus: ..., the free market found its natural and **[proper]** equilibrium. Uber is too good a service...
