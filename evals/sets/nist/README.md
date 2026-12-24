# NIST Digital Identity Guidelines, 2017 and 2025

Six documents from the US National Institute of Standards and Technology (NIST), and questions about them.

- `corpus/`: the documents as plain text, with their SHA-256 checksums and a short title for each in `MANIFEST.json`. The titles can be put at the top of every search passage (`title_lines` in `ingest.py`)
- `cases.jsonl`: 8 development questions

The questions used for the published comparison are kept outside the project so that nothing is tuned on them.

## Documents

Republished courtesy of the National Institute of Standards and Technology.

NIST says these works are not subject to copyright in the United States and may be reprinted. All six pages were downloaded on 2026-12-23.

| File | Document | Source |
|---|---|---|
| `nist_digital_identity_2017.txt` | SP 800-63-3, base volume | https://pages.nist.gov/800-63-3/sp800-63-3.html |
| `nist_identity_proofing_2017.txt` | SP 800-63A, volume A | https://pages.nist.gov/800-63-3/sp800-63a.html |
| `nist_authentication_2017.txt` | SP 800-63B, volume B | https://pages.nist.gov/800-63-3/sp800-63b.html |
| `nist_digital_identity_2025.txt` | SP 800-63-4, base volume | https://pages.nist.gov/800-63-4/sp800-63.html |
| `nist_identity_proofing_2025.txt` | SP 800-63A-4, volume A | https://pages.nist.gov/800-63-4/sp800-63a.html |
| `nist_authentication_2025.txt` | SP 800-63B-4, volume B | https://pages.nist.gov/800-63-4/sp800-63b.html |

The 2017 edition is dated June 2017 and includes updates as of 2020-03-02. NIST replaced it with the 2025 edition on 2025-08-01. The federation volume (C) of each edition isn't included.

## What was changed

The wording is NIST's. Only the form was changed:

- Three lines were added at the top of each file: title, volume and edition.
- Navigation, scripts, link addresses, the page-generation date and the 2017 tables of contents were removed.
- Images were left out, including third-party figures. Their alternative text is kept as `[Image: ...]`. Table 10-1 in the 2017 authentication volume and Figure 3 in the 2025 authentication volume are pictures, so their contents are missing.
- Tables are written one row at a time as `Column: value | Column: value`. A cell that spans several rows is repeated in each. Empty cells are left out.
- In Table 6-1 of the 2017 base volume, the spanning heading was joined to the column names and a row with a missing tag was repaired.
- Section numbers, list numbers and list letters that the pages draw with styling are written out.
- Footnotes appear as `[footnote N]` in the text and `Footnote N: ...` below it.

Some cross-references on NIST's own pages point to the wrong section. They were left as they are.
