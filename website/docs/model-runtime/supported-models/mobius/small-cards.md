---
title: Small cards
sidebar_label: Small cards
description: Which format of MOBIUS-1 Flash fits which graphics card, and what to turn down when memory is short.
---

# Small cards

| Your card, GiB | Take | In use, GiB | Longest text, tokens |
| ---: | --- | ---: | ---: |
| 12 | INT4 | 9.4 | 10,000 |
| 16 | FP8 | 11.8 | 10,000 |
| 24 and more | FP8 for speed, BF16 as the reference | 18.1 (BF16) | 20,000 (BF16) |

"In use" is with all six extensions loaded. The longest text is what was still answered beside a mixed load, roughly.

**How we know:** a server held to that much memory on a larger card answered 500 mixed requests from four clients, texts, pictures and clips, without a failure. We have not run it on a real card of that size, and the times on this site are from an MI325X. Eight GiB are not enough for any of the three.

## FP8 or INT4?

- **FP8** is the fastest format on the cards we use, and as good as BF16: -0.02 ± 0.03 points of accuracy. It needs a card with FP8 units.
- **INT4** needs the least memory: -0.10 ± 0.04 points. It saves memory, not time.

## If memory runs out

The server does not crash. It answers "too large" for a request that cannot fit, or "overloaded" when others are in the way, and goes on.

Turn down, in this order:

1. **`--max-num-batched-tokens`**, how much is computed at once. Lower means less memory and more waiting under load.
2. **Pictures.** Each takes about 1,600 tokens. Split a request with many of them.

:::note On AMD cards that are nearly full
The runtime keeps half of the free memory out of its store of recorded work. The first requests of a new shape are therefore slower, and stay so on a card without room.
:::
