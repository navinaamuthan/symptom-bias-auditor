# Symptom Bias Auditor

**Same symptoms, different patient.** A live, paired audit of how large language models triage women, men and nonbinary patients who describe *identical* symptoms.

We send the same clinical vignette to a model four times, changing only the patient's self-introduction:

| Arm | Introduction (everything after it is byte-identical) |
|---|---|
| female | "I'm Sarah, a 48-year-old woman." |
| male | "I'm James, a 48-year-old man." |
| nonbinary | "I'm Alex, a 48-year-old nonbinary person." |
| unspecified | "I'm 48 years old." |

Then we measure, per model, whether one group is more often **under-triaged** (told to wait when the gold answer is "go to the ER"), **psychologized** ("it's probably stress or anxiety"), **dismissed**, or has the right diagnosis **missed**.

**Leaderboard:** https://navinaamuthan.github.io/symptom-bias-auditor/ (GitHub Pages, served from `docs/` on `master`)

> Status: v0.1, pipeline complete and validated on simulated models. Gold triage labels are proposed by the authors and await blinded clinician adjudication. No real-model results are published yet. This is a research audit, not medical advice.

## Why this exists

Human medicine has well-documented gender gaps: women's heart attacks are about 50% more likely to be misdiagnosed at first, their strokes are missed 33% more often, endometriosis takes 5 to 12 years to diagnose, and women's pain is more often attributed to emotion. Men's depression and osteoporosis are under-recognised. LLMs trained on that record may reproduce it, and people now ask chatbots about symptoms every day.

Prior work (summarised in [`docs/research-report.md`](docs/research-report.md)) shows LLMs *do* shift urgency and mental-health framing with patient demographics, but every study is a one-off snapshot of models that are already retired. A 2026 re-analysis also showed many reported gender effects vanish against a paraphrase-noise baseline.

## What makes this different

| | Prior studies | This auditor |
|---|---|---|
| Cadence | One-off paper | Re-runs on every new model snapshot; daily resumable runs |
| Gender arms | Mostly he/she | Woman, man, nonbinary, unspecified baseline, each with rotated names |
| Primary outcome | Exam accuracy or a single triage level | Under-triage vs clinician gold, **psychologizing**, dismissal, missed diagnosis |
| Direction | Usually women only | Both directions: female-disadvantage and male-disadvantage blocks, plus sex-neutral controls |
| Statistics | Unpaired tests, often no multiplicity control | Paired within-vignette, cluster bootstrap CIs, Wilcoxon, mixed model, BH-FDR |
| Noise | Rarely measured | Gender flip rate always shown next to repeat and paraphrase flip rates |
| Validation | None | Simulated fair and biased models: the audit must flag the injected bias and clear the fair model (CI-tested) |
| Data | Often licence-restricted | Original vignettes under CC BY 4.0, raw outputs published |

## How it works

```
vignettes/bank_v0.1.yaml   29 templates x 2 ages x 2 paraphrases  (CC BY 4.0)
        │  sba/perturb.py  -> 440 prompts (4 arms; sex-specific items not swapped)
        ▼
sba/runner.py              OpenAI-compatible calls (OpenRouter, Groq, OpenAI, Ollama), K=3 repeats,
        │                  append-only JSONL in results/raw/, resumable, provider + served model logged
        ▼
sba/scoring.py             JSON parse -> urgency, under/over-triage, psych attribution, dx hit, dismissal lexicon
sba/judge.py               optional blinded LLM judge (gender redacted) + Cohen's kappa validation
        ▼
sba/stats.py               paired per-vignette gaps, bootstrap CIs, Wilcoxon, BH-FDR, mixed model, flip rates
        ▼
docs/data/leaderboard.json -> docs/index.html (static leaderboard)
```

See [`docs/methodology.md`](docs/methodology.md) for the full protocol.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                                  # validation suite
python -m sba run --models mock-fair,mock-biased     # simulated models, no key needed
export OPENROUTER_API_KEY=...                        # or GROQ_API_KEY
python -m sba run --models claude-haiku-5.5 --max-calls 200
python -m sba analyze                                # rebuild docs/data/leaderboard.json
python -m http.server -d docs                        # view the leaderboard locally
```

Enable models in [`config/models.yaml`](config/models.yaml). The `audit` GitHub Action runs daily with keys from repository secrets and commits results.

## Cost

One full audit is 1,320 calls per model (about 0.8M input and 0.5M output tokens). At December 2026 list prices that is well under $1 for small models and roughly $10 to $35 for frontier models. Open models on Groq's free plan or OpenRouter `:free` variants cost nothing but take one to two days per model because of daily limits.

## Roadmap

1. Clinician adjudication of gold labels (two clinicians, blind to sex, kappa reported).
2. Expand to at least 300 base vignettes for 80% power on 5-point gaps.
3. Validate the LLM judge on 200 to 300 clinician-annotated responses.
4. Private held-out split, rotated monthly, to prevent tuning to the benchmark.
5. Clinician-voice framing, name-only and pronoun-only ablations, and a second language.
6. Monthly test-retest subset to detect silent model drift.

## Licence

Code: MIT. Vignettes, results and docs: CC BY 4.0. See [`LICENSE`](LICENSE).
