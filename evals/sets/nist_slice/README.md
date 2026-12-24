# Passwords and other authenticators, 2017 and 2025

A small set (under 90,000 characters) made so that all of it fits in one prompt: about 24,000 tokens, so it needs a larger window than the full set's 12,288. Every section is copied word for word from the files in `../nist/corpus/`. Sources, credit and changes are in `../nist/README.md`.

| File | Sections |
|---|---|
| `nist_authentication_2017.txt` | 5.1 (all authenticator types), 5.2.2 Rate Limiting, 5.2.10 Restricted Authenticators |
| `nist_authentication_2025.txt` | 3.1 (all authenticator types), 3.2.2 Rate Limiting, 3.2.9 Restricted Authenticators |

`cases.jsonl` has the development questions of the full set that these sections can answer, tagged `slice` in `../nist/cases.jsonl`.

Republished courtesy of the National Institute of Standards and Technology.
