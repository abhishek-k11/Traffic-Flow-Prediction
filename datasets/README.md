# Delhi traffic counts

`delhi_wide.npz`: hourly GPS probe counts on 24,938 road segments, 11 to 30 August 2024.

| Array | Shape | Meaning |
|---|---|---|
| `counts` | 480 × 24,938 | Vehicles seen per hour, starting Sunday 11 August, 00:00 |
| `segments` | 24,938 | Segment ids from the original data |
| `names` | 24,938 | Street names |
| `lines` | 24,938 × 4 | Start longitude, start latitude, end longitude, end latitude |

Source: [New Delhi Traffic Probe & Analytics 2024](https://www.kaggle.com/datasets/rawsi18/new-delhi-traffic-probe-and-analytics-2024) by Ryan Madhuwala and Parv Mittal, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The counts are unchanged. Each road is reduced to its two end points, and other fields are left out.
