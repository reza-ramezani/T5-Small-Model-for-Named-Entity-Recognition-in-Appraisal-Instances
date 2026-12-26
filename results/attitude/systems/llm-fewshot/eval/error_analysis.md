# Error analysis

| Error type | Count | Share |
|---|---:|---:|
| correct | 38 | 4.9% |
| boundary_error | 75 | 9.6% |
| label_confusion_within_system | 56 | 7.2% |
| label_confusion_across_systems | 0 | 0.0% |
| missed | 452 | 57.9% |
| spurious | 160 | 20.5% |

## Most frequent label confusions (gold -> predicted)

- appreciation -> judgement: 29
- judgement -> appreciation: 19
- appreciation -> affect: 5
- judgement -> affect: 3

## Examples: boundary_error

- `uber_103.txt` gold=appreciation pred=appreciation: ...tions. When that happens something that **[once had value might not in the future]**. If you purchase a house or stock in an...
- `uber_103.txt` gold=judgement pred=judgement: **[Why do they need to be compensated]**? Technology has changed the market cond...
- `refugees_69.txt` gold=appreciation pred=appreciation: We **[need to concentrate more money and resources on stopping the war]** in Syria so that we eventually stop the...
- `refugees_69.txt` gold=appreciation pred=appreciation: ... the war in Syria so that we eventually **[stop the tsunami of refugees]**. The only reason peace seems to be not ...
- `hillary_87.txt` gold=judgement pred=judgement: ... the world ganged up on Clinton did it? **[And the globe and so many other media were really nice on trump]**? Get with it. The globe seems to think ...

## Examples: label_confusion_within_system

- `uber_103.txt` gold=judgement pred=appreciation: ...use or stock in an oil company, you are **[not guaranteed its value in perpetuity]**. These people made a speculative invest...
- `aboriginal_52.txt` gold=appreciation pred=judgement: ...ption , and despair . All those who can **[should get out and join the real world]**!
- `trump_106.txt` gold=judgement pred=appreciation: Victory of democracy over media **[collusion, corrupt political insiders and '1%' corporate elites and puppet masters]**!
- `aboriginal_11.tsv` gold=appreciation pred=judgement: Agreed, **[time to close the reserves or turn them into accountable  municipal governments]**.
- `hillary_100.txt` gold=appreciation pred=judgement: ...d notion that despite Hillary Clinton's **[deeply flawed and frankly troubling]** history, this one here must be revered ...

## Examples: missed

- `uber_103.txt` gold=appreciation pred=-: ... need to be compensated? Technology has **[changed]** the market conditions. When that happen...
- `uber_103.txt` gold=appreciation pred=-: ...alue in perpetuity. These people made a **[speculative]** investment and are now trying to sugges...
- `uber_103.txt` gold=judgement pred=-: ...de a speculative investment and are now **[trying to suggest it was a guarantee]**. I don't suspect that the city ever mad...
- `uber_103.txt` gold=appreciation pred=-: ...trying to suggest it was a guarantee. I **[don't suspect that the city ever made any guarantees]** about the value of taxi plates.
- `refugees_69.txt` gold=appreciation pred=-: ...he tsunami of refugees. The only reason **[peace]** seems to be not an option is the usual ...

## Examples: spurious

- `uber_103.txt` gold=- pred=appreciation: Why do they need to be compensated? **[Technology has changed the market conditions]**. When that happens something that once ...
- `uber_103.txt` gold=- pred=judgement: ...not guaranteed its value in perpetuity. **[These people made a speculative investment and are now trying to suggest it was a guarantee]**. I don't suspect that the city ever mad...
- `uber_103.txt` gold=- pred=judgement: ...t was a guarantee. I don't suspect that **[the city ever made any guarantees about the value of taxi plates]**.
- `refugees_69.txt` gold=- pred=judgement: ... peace seems to be not an option is the **[usual suspects of the 1%]** and the military-industrial complex pro...
- `refugees_69.txt` gold=- pred=judgement: ...is the usual suspects of the 1% and the **[military-industrial complex]** profiting from war and war refugees.
