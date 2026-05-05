# Rejected: stage3_multibucket_paired_v4

This was the final GA-gap refinement attempt before writing the report. It is not promoted.

## Why It Was Tried

Previous Stage 3 attempts could produce attractive short evaluations, but failed matched transfer. This run added multi-bucket parent-paired validation:

- three independent shared validation buckets per generation;
- every candidate compared against the current champion on identical seeds;
- candidate had to pass the paired gate on all buckets before being saved.

## Outcome

The best saved candidate passed the internal multi-bucket validation gate, but did not transfer to the fixed matched audit screens.

| Evaluation | Parent champion | V4 candidate |
|---|---:|---:|
| `0-399` mean score | `+0.2075` | `+0.1225` |
| `1000-1399` mean score | `+0.2275` | `+0.1200` |
| `0-399` lose rate | `6.5%` | `12.75%` |
| `1000-1399` lose rate | `8.5%` | `12.25%` |

## Decision

Reject. The final selected policy remains:

`stage2_attack_lossctrl_v6_screen_g40`

Stable champion path:

`outputs/champions/current_best_genome.pkl`

## Scientific Takeaway

This negative result is useful for the report. It shows that I did not promote a lucky short-evaluation policy. Even after stricter multi-bucket parent-paired validation, local mutation refinement still failed to beat the current champion on fixed held-out matched screens.

The correct final story is:

- from-scratch NEAT succeeded and passed full internal-AI evaluation;
- the final policy remains below the official GA / teacher reference;
- several principled GA-gap refinement attempts were tried;
- none passed the matched transfer gate, so they were kept as rejected ablations.

