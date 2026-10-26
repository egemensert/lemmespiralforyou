# Emotion transition data (Thornton & Tamir, 2017)

## Files

**`study3_transition_odds.csv`**: an 18 × 18 matrix of transition **odds**.
- Each cell compares two probabilities: emotion *j* at the next report, given emotion *i* now,
  versus emotion *j* at its base rate.
- 1 means no relationship.
- Rows are the "from" emotion and columns are the "to" emotion.

**`study3_frequencies.csv`**: the base rate of each emotion (the share of reports that include
it). People could report several emotions at once, so the rates don't sum to 1.

## Source

Thornton, M. A., & Tamir, D. I. (2017). Mental models accurately predict emotion transitions.
*PNAS*, 114(23), 5982–5987. https://doi.org/10.1073/pnas.1616056114

- Data: https://osf.io/zrdpa/ (`study3/ground_transition_odds.csv`, `study3/ground_frequencies.csv`)
- License: **CC-BY 4.0**

Study 3 re-analyzes the experience-sampling data from Trampe, Quoidbach & Taquet (2015),
*Emotions in Everyday Life*, PLOS ONE (https://doi.org/10.1371/journal.pone.0145450):
- the "58 seconds" smartphone app;
- more than 11,000 people;
- 18 emotions.

## Caveat

Consecutive reports are **hours** apart, not the ~30 seconds between our steps. Use the data
for *which* emotions follow which, not for *how fast*.
