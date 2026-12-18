# Legal embedding inputs

Place the files for the desired notebook in this directory. Keep case-level inputs local.

| Prompt | Original names | Substituted names |
| --- | --- | --- |
| Exoneration decision | `correct_exonerated.csv` | `fake_exonerated.csv` |
| Evidence | `correct_evidence.csv` | `fake_evidence.csv` |
| Eyewitness testimony | `correct_testimony.csv` | `fake_testimony.csv` |

Each CSV needs one row per case and two case-sensitive columns. The `embedding` field holds a quoted list of 1,536 finite numbers. The `Category` field holds the recorded binary outcome. Use consistent labels and case ordering across all six tables. The filenames describe the text condition and prompt. Both classes belong in each file.

Example with a shortened, invented vector for formatting only

```csv
embedding,Category
"[0.013, -0.042, 0.008]",0
```

The notebooks use Python’s `literal_eval` to parse vectors. Supply trusted files, check for missing values and zero-norm vectors, and verify the outcome coding against the source before interpreting results. The earlier matrix in the original repository has a different format.
