# Latent NTP checkpoint analyses

Final 256D bilinear [1,2]+[1] checkpoints: no-latent confidence-0.1 control,
dense Latent NTP and low-rank Latent NTP. Both latent weights are 0.1. All
models use the same 32 full PG19 validation windows (524,288 bytes), seed 1234,
threshold-0.5 emissions, saved B16/T16384 and one deterministic inference route.
The two maintained analysis scripts share one collected inference cache.

## Within-patch aging

| Model | Early NLL | Late NLL | Late minus early | Window-bootstrap 95% CI |
|---|---:|---:|---:|---|
| No latent | 0.5899 | 1.0757 | +0.4857 | [0.4458, 0.5219] |
| Dense latent | 0.5439 | 0.8822 | +0.3383 | [0.3165, 0.3596] |
| Low-rank latent | 0.5644 | 1.0609 | +0.4965 | [0.4488, 0.5372] |

These compare first/last interior thirds of each completed patch of at least
four bytes, with equal patch weight. Paired-patch counts are 43,163 / 48,105 /
40,588, respectively. All three retain a positive within-patch NLL increase.
Dense's increase is about 30% smaller than the control's; low-rank is similar.
The integer after/before-emission and fractional-age curves are also produced.
Emission at byte j first influences prediction of byte j+1; the age-zero endpoint
therefore does not measure the effect of conditioning on that new emission.

Dense's emission-byte NLL endpoint is higher (1.7189 versus 1.5096 control and
1.4836 low-rank). Different boundary placements redistribute which byte types
occupy each bin. Smaller within-patch aging is not sufficient to improve total
NLL: subset NLLs are 1.02755 / 1.03245 / 1.02324. These are associations under
each policy, not causal same-patch interventions or evidence of better coarse
representations independently of tokenizer changes. The small validation subset
is not a replacement for the completed full-validation evaluation.

## Emissions

| Model | Emission rate | Mean patch bytes | Mean modal confidence | Cuts after whitespace | Cuts inside ASCII words |
|---|---:|---:|---:|---:|---:|
| No latent | 35.28% | 2.83 | 97.28% | 0.81% | 76.85% |
| Dense latent | 33.38% | 3.00 | 96.98% | 5.68% | 75.56% |
| Low-rank latent | 36.97% | 2.70 | 97.67% | 0.00% | 76.33% |

The last two columns are shares of emitted boundaries, not conditional emission
probabilities. Boundary categories overlap. Placement excludes the final window
byte. ASCII word runs are the script's word definition.

Boundary F1: control versus dense 0.7863; control versus low-rank 0.9608;
dense versus low-rank 0.7723. Low-rank mostly preserves the control's segmentation;
dense changes it more. All strongly favor cuts after consonants: these account
for 94.38% / 88.15% / 94.07% of cuts, respectively. None is primarily a whitespace
segmentation policy. Mean modal confidence is max(p,1-p), not emission probability;
near-99% confidence positions are rare under the shared confidence penalty.

## Artifacts

- [Patch-age plot](../../runs/analysis/latent-ntp-probes/patch-age/patch-age.png), [bin counts and NLL](../../runs/analysis/latent-ntp-probes/patch-age/bins.csv), [full patch-age report](../../runs/analysis/latent-ntp-probes/patch-age/REPORT.md).
- [Emission statistics, overlap and text examples](../../runs/analysis/latent-ntp-probes/emissions/BOUNDARIES.md), [character rates](../../runs/analysis/latent-ntp-probes/emissions/boundary-characters.png), [patch-length distributions](../../runs/analysis/latent-ntp-probes/emissions/patch-lengths.png).
- [Shared cache provenance](../../runs/analysis/latent-ntp-probes/patch-age/cache/probe-manifest.json) records window offsets and checkpoint/config hashes.

No training or model-code changes were made for this analysis.
