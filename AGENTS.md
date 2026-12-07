# Instructions for AI reviewers

This repository is NFL Interception Lab, a Streamlit research dashboard about quarterback interceptions.
Developer rules are in `CLAUDE.md`; reviewers should know them too.

## Code Review Rules

- Flag as P1 any change that uses information not available before the forecast or evaluation cutoff (future leakage), or that changes the locked evaluation protocol in `EVALUATION_PROTOCOL.md`.
- Flag as P1 any change to probability, calibration or evaluation maths that is not covered by a new or updated test.
- Flag as P1 any secret, token, key or personal data added to code, logs or data files.
- Flag as P1 any change to `.github/`, `CLAUDE.md` or `AGENTS.md`, or a change that goes beyond the linked issue's acceptance criteria.
- Flag as P0 anything likely to stop the Streamlit app from loading (`app.py` errors, missing dependencies).
- Do not flag style-only issues.
