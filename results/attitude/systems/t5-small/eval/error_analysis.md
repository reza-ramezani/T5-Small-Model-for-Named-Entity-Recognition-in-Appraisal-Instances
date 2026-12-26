# Error analysis

| Error type | Count | Share |
|---|---:|---:|
| correct | 138 | 16.8% |
| boundary_error | 62 | 7.5% |
| label_confusion_within_system | 96 | 11.7% |
| label_confusion_across_systems | 0 | 0.0% |
| missed | 325 | 39.5% |
| spurious | 202 | 24.5% |

## Most frequent label confusions (gold -> predicted)

- judgement -> appreciation: 59
- appreciation -> judgement: 30
- affect -> appreciation: 6
- affect -> judgement: 1

## Examples: boundary_error

- `uber_103.txt` gold=appreciation pred=appreciation: ...trying to suggest it was a guarantee. I **[don't suspect that the city ever made any guarantees]** about the value of taxi plates.
- `refugees_69.txt` gold=appreciation pred=appreciation: We **[need to concentrate more money and resources on stopping the war]** in Syria so that we eventually stop the...
- `hillary_87.txt` gold=judgement pred=judgement: ... trump? Get with it. The globe seems to **[think we are stupid]**.
- `aboriginal_52.txt` gold=appreciation pred=appreciation: ...ption , and despair . All those who can **[should get out and join the real world]**!
- `uber_17.txt` gold=appreciation pred=appreciation: Canada **[simply loves cartels]**, from milk to cheese to poultry to taxi...

## Examples: label_confusion_within_system

- `uber_103.txt` gold=judgement pred=appreciation: **[Why do they need to be compensated]**? Technology has changed the market cond...
- `uber_103.txt` gold=judgement pred=appreciation: ...de a speculative investment and are now **[trying to suggest it was a guarantee]**. I don't suspect that the city ever mad...
- `refugees_69.txt` gold=judgement pred=appreciation: ... peace seems to be not an option is the **[usual suspects of the 1% and the military-industrial complex]** profiting from war and war refugees.
- `watch_86.txt` gold=appreciation pred=judgement: Wow, **[Seiko's cost that much]**? For half that you can buy a 75 year ol...
- `watch_86.txt` gold=appreciation pred=judgement: Wow, Seiko's cost that much? **[For half that you can buy a 75 year old Bulova]**, which will run another 75 years.

## Examples: missed

- `uber_103.txt` gold=appreciation pred=-: ... need to be compensated? Technology has **[changed]** the market conditions. When that happen...
- `uber_103.txt` gold=judgement pred=-: ...use or stock in an oil company, you are **[not guaranteed its value in perpetuity]**. These people made a speculative invest...
- `refugees_69.txt` gold=appreciation pred=-: ... the war in Syria so that we eventually **[stop the tsunami of refugees]**. The only reason peace seems to be not ...
- `refugees_69.txt` gold=appreciation pred=-: ...he tsunami of refugees. The only reason **[peace]** seems to be not an option is the usual ...
- `refugees_69.txt` gold=judgement pred=-: ... 1% and the military-industrial complex **[profiting]** from war and war refugees.

## Examples: spurious

- `uber_103.txt` gold=- pred=appreciation: ... need to be compensated? Technology has **[changed the market conditions]**. When that happens something that once ...
- `uber_103.txt` gold=- pred=appreciation: ...once had value might not in the future. **[If you purchase a house or stock in an oil company, you are not guaranteed its value in perpetuity]**. These people made a speculative invest...
- `refugees_69.txt` gold=- pred=appreciation: ...gees. The only reason peace seems to be **[not an option]** is the usual suspects of the 1% and the...
- `trump_74.txt` gold=- pred=judgement: **[Sorry]**. I meant a water pipeline from Canada t...
- `trump_74.txt` gold=- pred=judgement: Sorry. I **[meant a water pipeline]** from Canada to California.
