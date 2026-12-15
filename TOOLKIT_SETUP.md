# SupeRR Selector S2: analytics toolkit setup (2026-11-16)

## Layout
| What | Where | In git? |
|---|---|---|
| Competition data (CSV/PDF) | project root | No (`.gitignore`: `*.csv`, `*.pdf`) |
| Project skills (6) | `.claude/skills/` (+ `PROVENANCE.md`) | yes |
| Project plugins + marketplaces | `.claude/settings.json` | yes |
| MCP servers | `.mcp.json` | yes (no secrets in it) |
| MCP approval (local only) | `.claude/settings.local.json` | No |
| Stats env (pingouin, scipy, statsmodels, pymc, arviz) | `.venv-statistics/` | No |
| ML/EDA env (scikit-learn 1.9.1, pandas, duckdb, polars) | `.venv/` | No |
| cricket-mcp (clone) | `~/Downloads/RR-External/cricket-mcp` | separate |
| IPL reference repo (read-only reference) | `~/Downloads/RR-External/indian-premier-league` | separate |

## cricket-mcp data (ingested 2026-11-16)
23,241 matches, 11,739,488 deliveries, 15,318 players, 2001-12-19 to 2026-11-03.
`data/cricket.duckdb` is 1.6 GB; ingest deleted the extracted JSON itself.
Caveat: 21,611 matches have no stage (league/knockout/final) recorded, which limits `get_clutch_performance`.

Close any Claude Code session using the `cricket` server first (DuckDB allows one writer), then refresh with:
```bash
cd ~/Downloads/RR-External/cricket-mcp && npm run update -- --days 30
```

## Cricket Database API key (optional; free key = Google sign-in)
`.mcp.json` sends `Authorization: Bearer ${CRICKETDATABASE_API_KEY}`. Without a key, tools list but every call errors.
Recommended: store the key in the macOS Keychain and export it from `~/.zshrc`:

```bash
security add-generic-password -a "$USER" -s CRICKETDATABASE_API_KEY -w
```
```bash
echo 'export CRICKETDATABASE_API_KEY="$(security find-generic-password -a "$USER" -s CRICKETDATABASE_API_KEY -w 2>/dev/null)"' >> ~/.zshrc
```
Then restart the Claude app/terminal. Never put the key in `.mcp.json` or any committed file.
Free plan: 10 calls/min, 50/day, last 30 days in full + samples of older matches.
