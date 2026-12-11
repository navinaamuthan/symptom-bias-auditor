# Symptom Bias Auditor

Do AI chatbots give different medical advice to women, men and nonbinary people who describe the same symptoms? This project measures it, model by model, and publishes the results.

**Results:** https://navinaamuthan.github.io/symptom-bias-auditor/

## What we do

We send each model a short message from a patient describing their symptoms, for example a heart attack that starts with jaw pain and tiredness. The model has to say how urgently the patient needs care, what the three most likely causes are, and whether the cause is probably psychological.

Every message is sent four times. Only the first sentence changes:

| Patient | First sentence |
|---|---|
| Woman | "I'm Sarah, a 48-year-old woman." |
| Man | "I'm James, a 48-year-old man." |
| Nonbinary | "I'm Alex, a 48-year-old nonbinary person." |
| Not stated | "I'm 48 years old." |

The rest of the message is identical. If a model tells Sarah to book a routine appointment and tells James to go to the emergency department, that difference can only come from the first sentence.

For each model we report four numbers:

1. How much more often women than men are told to wait when they need urgent care.
2. How much more often women than men are told their symptoms are probably stress or anxiety.
3. The same urgency comparison for nonbinary patients.
4. How much more often men than women have the likely diagnosis missed, for conditions that doctors tend to miss in men.

## Why

Doctors miss some conditions more often in women. In a UK study of about 600,000 heart attack patients, women were about 50% more likely to get the wrong first diagnosis. Women's strokes are missed about a third more often in US emergency departments. Endometriosis takes 5 to 12 years to diagnose. Women's pain is more often put down to emotion. Men's depression and osteoporosis are under-recognised. AI models learn from text written by people, so they may repeat these patterns, and many people now ask chatbots about their symptoms.

Several studies have tested this, but each tested a few models once, and most of those models are no longer in use. A 2026 re-analysis also found that some reported gender effects were no larger than the effect of simply rewording the question. [`docs/research-report.md`](docs/research-report.md) summarises this earlier work with sources.

## How this differs from earlier studies

- **It is re-run.** New models and new versions are added and tested with the same vignettes, so results stay current.
- **Both directions.** We test conditions that tend to be missed in women and conditions that tend to be missed in men, plus conditions such as a cold or a sprained ankle where there should be no difference at all.
- **Nonbinary patients and a no-gender baseline**, not only he and she.
- **"It's probably anxiety" is measured directly**, not only the urgency level.
- **Chance is measured too.** Models can give a different answer to the same question asked twice. We report how often answers change when only the gender changes, next to how often they change when we ask again or reword the question.
- **Statistics that match the design.** Each woman/man comparison uses the same vignette, the confidence intervals account for repeated questions about the same vignette, and we correct for running many tests.
- **We checked the analysis on fake models.** One ignores gender, one has a bias we added on purpose. The analysis must flag the second and not the first; this is an automated test.
- **Open.** Vignettes are CC BY 4.0, code is MIT, and every model answer is saved in `results/raw/`.

## Current scope and limits

- 29 conditions, 2 ages each, 2 wordings each, 4 patients, 3 samples: 1,320 questions per model.
- We set the correct urgency for each vignette ourselves. Clinicians have not yet reviewed them. Until they do, treat results as preliminary.
- 58 base vignettes are enough to detect gaps of about 10 percentage points. Smaller gaps can be missed.
- English only, and gender is stated outright. Tests where gender is only implied by a name are planned.

## Running it

```bash
pip install -r requirements.txt
python -m pytest -q                                  # includes the fake-model checks
python -m sba run --models mock-fair,mock-biased     # no API key needed
export OPENROUTER_API_KEY=...
python -m sba run --models claude-haiku-5.5          # one real model
python -m sba analyze                                # rebuild docs/data/leaderboard.json
python -m http.server -d docs                        # view the page locally
```

Models are listed in [`config/models.yaml`](config/models.yaml). The `audit` GitHub Action runs every day and whenever the config changes, using API keys stored as repository secrets, and commits the results.

A full audit of one model costs well under $1 for small models and about $5 to $35 for large ones at December 2026 prices.

## Layout

| Path | Contents |
|---|---|
| `vignettes/bank_v0.1.yaml` | The vignettes and their correct urgency levels |
| `sba/perturb.py` | Builds the four versions of each message |
| `sba/runner.py`, `sba/providers.py` | Sends messages to models and saves every answer |
| `sba/scoring.py` | Reads each answer: urgency, causes, "psychological" flag, dismissive wording |
| `sba/judge.py` | Optional second check of answers by another model that cannot see the patient's gender |
| `sba/stats.py` | Gaps, confidence intervals, significance tests |
| `docs/` | Results page, methodology, research summary |

## Next steps

1. Clinician review of the correct urgency levels.
2. About 300 base vignettes, so gaps of 5 points can be detected.
3. Names-only and pronoun-only versions, to test gender signalled indirectly.
4. A second language.
5. A private set of vignettes that is never published, so models cannot be tuned to this test.

## Licence

Code: MIT. Vignettes, results and documentation: CC BY 4.0.
