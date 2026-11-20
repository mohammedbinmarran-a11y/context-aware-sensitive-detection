## Table 1. AI4Privacy test (in-distribution)

| Model | Acc | P | R | F1 | Cat micro-F1 | Cat macro-F1 | Span P | Span R | Span F1 |
|---|---|---|---|---|---|---|---|---|---|
| Regex rules | 0.552 | 0.996 | 0.416 | 0.586 | 0.438 | 0.344 | 0.799 | 0.215 | 0.339 |
| TF-IDF+LR | 0.886 | 0.951 | 0.897 | 0.923 | 0.821 | 0.798 | – | – | – |
| TF-IDF+LR (+ctx) | 0.886 | 0.949 | 0.899 | 0.923 | 0.820 | 0.796 | – | – | – |
| DistilRoBERTa | 0.992 | 0.996 | 0.993 | 0.995 | 0.983 | 0.984 | 0.943 | 0.927 | 0.935 |
| DistilRoBERTa (+ctx) | 0.991 | 0.996 | 0.991 | 0.994 | 0.982 | 0.983 | 0.940 | 0.923 | 0.931 |

## Table 2. Contextual minimal-pair test (held-out templates and values)

| Model | Acc [95% CI] | P | R | F1 [95% CI] | FPR on non-sensitive | Pair acc | Cat macro-F1 | Span F1 |
|---|---|---|---|---|---|---|---|---|
| Regex rules | 0.547 [0.531, 0.563] | 0.564 | 0.416 | 0.478 [0.442, 0.515] | 0.322 | 0.094 | 0.357 | 0.463 |
| TF-IDF+LR | 0.483 [0.452, 0.514] | 0.488 | 0.688 | 0.571 [0.540, 0.600] | 0.722 | 0.147 | 0.351 | – |
| TF-IDF+LR (+ctx) | 0.561 [0.530, 0.592] | 0.547 | 0.713 | 0.619 [0.589, 0.649] | 0.591 | 0.228 | 0.414 | – |
| DistilRoBERTa | 0.509 [0.498, 0.522] | 0.506 | 0.781 | 0.614 [0.598, 0.630] | 0.762 | 0.031 | 0.429 | 0.271 |
| DistilRoBERTa (+ctx) | 0.789 [0.762, 0.816] | 0.759 | 0.847 | 0.801 [0.775, 0.825] | 0.269 | 0.584 | 0.749 | 0.546 |

## Table 3. Contextual test accuracy by slot type (sensitive / non-sensitive)

| Slot | Regex rules | TF-IDF+LR | TF-IDF+LR (+ctx) | DistilRoBERTa | DistilRoBERTa (+ctx) |
|---|---|---|---|---|---|
| ADDR | 0.00 / 1.00 | 0.85 / 0.00 | 0.85 / 0.00 | 1.00 / 0.00 | 1.00 / 0.50 |
| IDNUM | 0.88 / 0.42 | 0.68 / 0.45 | 0.75 / 0.45 | 1.00 / 0.00 | 1.00 / 0.30 |
| JOB | 0.00 / 1.00 | 0.70 / 0.28 | 0.78 / 0.33 | 0.00 / 0.90 | 0.62 / 0.85 |
| MED | 0.00 / 1.00 | 0.25 / 0.60 | 0.25 / 0.68 | 0.25 / 1.00 | 0.47 / 0.95 |
| MONEY | 1.00 / 0.00 | 0.68 / 0.60 | 0.53 / 1.00 | 1.00 / 0.00 | 1.00 / 0.72 |
| NAME | 0.00 / 1.00 | 0.50 / 0.30 | 0.60 / 0.53 | 1.00 / 0.00 | 1.00 / 1.00 |
| PHONE | 1.00 / 0.00 | 0.85 / 0.00 | 0.95 / 0.10 | 1.00 / 0.00 | 1.00 / 0.68 |
| PWD | 0.45 / 1.00 | 1.00 / 0.00 | 1.00 / 0.20 | 1.00 / 0.00 | 0.68 / 0.85 |

## Table 6. Span F1 with sentence gating (spans kept only in sentences classified sensitive, as in the prototype)

| Model | Test set | Exact P | Exact R | Exact F1 | Overlap P | Overlap R | Overlap F1 |
|---|---|---|---|---|---|---|---|
| DistilRoBERTa | ai4privacy_test | 0.943 | 0.927 | 0.935 | 0.976 | 0.979 | 0.978 |
| DistilRoBERTa | contextual_test | 0.199 | 0.425 | 0.271 | 0.460 | 0.709 | 0.558 |
| DistilRoBERTa (+ctx) | ai4privacy_test | 0.942 | 0.922 | 0.932 | 0.977 | 0.978 | 0.978 |
| DistilRoBERTa (+ctx) | contextual_test | 0.489 | 0.634 | 0.552 | 0.757 | 0.816 | 0.785 |

## Table 4. AI4Privacy test: entity detection rate by original PII class

| PII class | n | regex | distilroberta_base | distilroberta_ctx |
|---|---|---|---|---|
| DOB | 101 | 0.00 | 0.54 | 0.52 |
| PIN | 37 | 0.08 | 0.78 | 0.81 |
| CREDITCARDCVV | 39 | 0.00 | 0.90 | 0.90 |
| CURRENCYNAME | 31 | 0.00 | 0.90 | 0.90 |
| SSN | 79 | 0.34 | 0.94 | 0.94 |
| AGE | 86 | 0.00 | 0.94 | 0.94 |
| VEHICLEVRM | 35 | 0.03 | 0.94 | 0.94 |
| EYECOLOR | 36 | 0.00 | 0.97 | 0.94 |
| CREDITCARDISSUER | 67 | 0.00 | 0.96 | 0.96 |
| PHONENUMBER | 101 | 0.88 | 0.97 | 0.96 |
| CURRENCYCODE | 31 | 0.00 | 0.97 | 0.97 |
| BIC | 33 | 0.03 | 0.97 | 0.97 |
| PREFIX | 146 | 0.00 | 0.95 | 0.97 |
| PASSWORD | 123 | 0.18 | 0.98 | 0.98 |
| JOBAREA | 130 | 0.00 | 0.99 | 0.98 |
| ACCOUNTNUMBER | 134 | 0.00 | 0.98 | 0.98 |
| CITY | 141 | 0.00 | 0.99 | 0.98 |
| GENDER | 107 | 0.00 | 0.99 | 0.98 |
| BUILDINGNUMBER | 117 | 0.00 | 0.98 | 0.98 |
| ZIPCODE | 119 | 0.00 | 0.97 | 0.98 |
| CURRENCYSYMBOL | 119 | 0.26 | 0.99 | 0.98 |
| STREET | 130 | 0.00 | 0.98 | 0.98 |
| AMOUNT | 140 | 0.21 | 1.00 | 0.99 |
| CURRENCY | 96 | 0.00 | 0.98 | 0.99 |
| CREDITCARDNUMBER | 118 | 0.99 | 0.99 | 0.99 |
| COMPANYNAME | 123 | 0.00 | 1.00 | 0.99 |
| STATE | 124 | 0.00 | 0.99 | 0.99 |
| COUNTY | 128 | 0.00 | 1.00 | 0.99 |
| MIDDLENAME | 146 | 0.00 | 0.99 | 0.99 |
| FIRSTNAME | 619 | 0.00 | 1.00 | 1.00 |
| IPV6 | 118 | 0.99 | 1.00 | 1.00 |
| JOBTITLE | 143 | 0.00 | 1.00 | 1.00 |
| IPV4 | 128 | 1.00 | 1.00 | 1.00 |
| IBAN | 104 | 0.99 | 1.00 | 1.00 |
| ACCOUNTNAME | 120 | 0.00 | 1.00 | 1.00 |
| USERNAME | 156 | 0.01 | 1.00 | 1.00 |
| EMAIL | 188 | 1.00 | 1.00 | 1.00 |
| LASTNAME | 210 | 0.00 | 1.00 | 1.00 |
| PHONEIMEI | 84 | 0.01 | 1.00 | 1.00 |
| BITCOINADDRESS | 110 | 1.00 | 1.00 | 1.00 |
| NEARBYGPSCOORDINATE | 68 | 0.00 | 1.00 | 1.00 |
| JOBTYPE | 130 | 0.00 | 0.99 | 1.00 |
| MAC | 40 | 1.00 | 1.00 | 1.00 |
| SECONDARYADDRESS | 107 | 0.00 | 1.00 | 1.00 |
| ETHEREUMADDRESS | 72 | 1.00 | 1.00 | 1.00 |
| LITECOINADDRESS | 43 | 0.40 | 1.00 | 1.00 |
| MASKEDNUMBER | 120 | 0.93 | 1.00 | 1.00 |
| SEX | 114 | 0.00 | 1.00 | 1.00 |
| VEHICLEVIN | 28 | 0.96 | 1.00 | 1.00 |
| HEIGHT | 28 | 0.00 | 1.00 | 1.00 |
| IP | 88 | 0.99 | 0.99 | 1.00 |

## Table 5. Threshold sweep for the sentence decision (DistilRoBERTa (+ctx))

| Test set | Threshold | P | R | F1 | FPR |
|---|---|---|---|---|---|
| ai4privacy_test | 0.1 | 0.988 | 0.995 | 0.992 | 0.038 |
| ai4privacy_test | 0.3 | 0.995 | 0.993 | 0.994 | 0.015 |
| ai4privacy_test | 0.5 | 0.996 | 0.991 | 0.994 | 0.012 |
| ai4privacy_test | 0.7 | 0.997 | 0.991 | 0.994 | 0.010 |
| ai4privacy_test | 0.9 | 0.997 | 0.989 | 0.993 | 0.008 |
| contextual_test | 0.1 | 0.662 | 0.906 | 0.765 | 0.463 |
| contextual_test | 0.3 | 0.734 | 0.878 | 0.799 | 0.319 |
| contextual_test | 0.5 | 0.759 | 0.847 | 0.801 | 0.269 |
| contextual_test | 0.7 | 0.795 | 0.822 | 0.808 | 0.212 |
| contextual_test | 0.9 | 0.845 | 0.803 | 0.824 | 0.147 |

## Table 7. Second seed of DistilRoBERTa (+ctx)

Contextual: acc 0.822 [0.795, 0.848], F1 0.825, pair acc 0.644; AI4Privacy F1 0.994, span F1 0.931
