<!-- evalwatch-compare -->
### evalwatch: FAIL: 29 regressions, 1 improvement (mrr regressed (significant)); gate 'significant'

| scorer | paired | baseline | candidate | change | p | status |
|---|--:|--:|--:|--:|--:|---|
| `recall@3` | 50 | 84% | 76% | -8 pts | 0.22 | worse, within noise |
| `mrr` | 50 | 74% | 56% | -18 pts | 0.00 | regressed (significant) |
| `contains-any` | 50 | 52% | 42% | -10 pts | 0.06 | worse, within noise |
| `judge:key-facts` | 50 | 54% | 44% | -10 pts | 0.06 | worse, within noise |
| `groundedness` | 44 | 98% | 86% | -11 pts | 0.06 | worse, within noise |

- **Note:** with 50 paired cases, a drop needs at least 6 more regressions than improvements to count (about 12% of the set) at alpha 0.05
- **Run:** latency_p50_ms: 0.06 ms -> 0.04 ms
- **Run:** latency_p95_ms: 0.08 ms -> 0.06 ms

<details><summary>29 regressed cases</summary>

| case | scorer | before | after |
|---|---|---|---|
| `q01` | `recall@3` | found 1/1 in top 3 | found 0/1 in top 3; missing returns-window |
| `q08` | `recall@3` | found 1/1 in top 3 | found 0/1 in top 3; missing refund-timing |
| `q30` | `recall@3` | found 1/1 in top 3 | found 0/1 in top 3; missing warranty-general |
| `q36` | `recall@3` | found 1/1 in top 3 | found 0/1 in top 3; missing trail-club |
| `q44` | `recall@3` | found 1/1 in top 3 | found 0/1 in top 3; missing down-care |
| `q01` | `mrr` | first relevant at rank 1 (returns-window) | no relevant document in 3 results |
| `q08` | `mrr` | first relevant at rank 1 (refund-timing) | no relevant document in 3 results |
| `q22` | `mrr` | first relevant at rank 1 (order-tracking) | first relevant at rank 2 (order-tracking) |
| `q25` | `mrr` | first relevant at rank 1 (order-changes) | first relevant at rank 2 (order-changes) |
| `q30` | `mrr` | first relevant at rank 1 (warranty-general) | no relevant document in 1 results |
| `q40` | `mrr` | first relevant at rank 1 (rentals) | first relevant at rank 2 (rentals) |
| `q44` | `mrr` | first relevant at rank 1 (down-care) | no relevant document in 3 results |
| `q47` | `mrr` | first relevant at rank 1 (stove-fuel) | first relevant at rank 2 (stove-fuel) |
| `q50` | `mrr` | first relevant at rank 1 (payment-methods) | first relevant at rank 3 (payment-methods) |
| `q01` | `contains-any` | found | none found of 1 |
| `q08` | `contains-any` | found | none found of 1 |
| `q22` | `contains-any` | found | none found of 1 |
| `q25` | `contains-any` | found | none found of 2 |
| `q30` | `contains-any` | found | none found of 1 |
| `q01` | `judge:key-facts` | The output states the key fact that the return period is 60 days, which matches the reference answer. The additional de… | The output discusses refund processing times (7 business days) instead of the return deadline. The key fact about the n… |
| `q08` | `judge:key-facts` | The output states the key fact that refunds take 7 business days, which matches the reference answer. The additional de… | The output does not state the key fact about the refund timeline (7 business days). Instead, it provides unrelated info… |
| `q22` | `judge:key-facts` | The output states that orders placed after 2 pm on Friday ship on Monday, which matches the key fact in the reference a… | The output does not state the key fact that the item ships on Monday, which is the reason for the delay. Instead, it di… |
| `q25` | `judge:key-facts` | The output states that an order can be changed within 1 hour, which matches one of the acceptable key facts in the refe… | The output discusses tracking links and warehouse shipping times, which is unrelated to the user's question about fixin… |
| `q30` | `judge:key-facts` | The output correctly identifies that products from other brands are covered by their manufacturer's warranty, which mat… | The output discusses bank processing times, which is unrelated to the question about headlamp coverage. It fails to sta… |
| `q08` | `groundedness` | 2/2 claims supported | now skipped: answer makes no factual claims |
| `q30` | `groundedness` | 1/1 claims supported | now skipped: answer makes no factual claims |
| `q40` | `groundedness` | 5/5 claims supported | now skipped: answer makes no factual claims |
| `q44` | `groundedness` | 3/3 claims supported | 2/4 claims supported. not in context: 'You can clean the feathers with cold water.'; 'You can clean the feathers with m… |
| `q47` | `groundedness` | 2/2 claims supported | now skipped: answer makes no factual claims |

</details>

<details><summary>1 improved cases</summary>

- `q09` (recall@3)

</details>
