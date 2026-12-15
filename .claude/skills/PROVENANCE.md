# Skill provenance (installed 2026-11-16)

| Skill | Source | Commit |
|---|---|---|
| statistical-analysis | https://github.com/K-Dense-AI/scientific-agent-skills skills/statistical-analysis | ec59a29a03d5c40f73ab40878df04860bc00e876 |
| scikit-learn | https://github.com/K-Dense-AI/scientific-agent-skills skills/scikit-learn | ec59a29a03d5c40f73ab40878df04860bc00e876 |
| programmatic-eda | https://github.com/nimrodfisher/data-analytics-skills 01-data-quality-validation/programmatic-eda | 9449d363e1ae43cf1706c73bebc16774e339c427 |
| analysis-qa-checklist | https://github.com/nimrodfisher/data-analytics-skills 05-stakeholder-communication/analysis-qa-checklist | 9449d363e1ae43cf1706c73bebc16774e339c427 |
| analysis-assumptions-log | https://github.com/nimrodfisher/data-analytics-skills 02-documentation-knowledge/analysis-assumptions-log | 9449d363e1ae43cf1706c73bebc16774e339c427 |
| cricketdatabase | https://cricketdatabase.com/skill.md | fetched 2026-11-16, sha256 bf25e93211a5b054 |

## Manual-only (2026-11-21)
All six skills carry `disable-model-invocation: true`: Claude never loads them on its own; run them with `/<skill-name>`. Remove that line from a SKILL.md to let Claude use it automatically again.
