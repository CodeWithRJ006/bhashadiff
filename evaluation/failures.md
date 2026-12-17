# BhashaDiff Failure Analysis (Report G)

## 1. Real Param 2 Cross-Script Retrieval Failures (824 Held-Out Test Split)
- **`eng_to_tel` (`in22_gen_test_0055`)**: True rank `2` (true cos `0.7792` vs top-pred cos `0.7836`). EN: `The current regulations are, however, applicable to Payment Aggregators processing online or e-...`

## 2. Negation & Polarity Sensitivity (Actual Param 2 Cosines)
- **`neg_01` (eligibility)**: EN cosine = **`0.864`** | `The applicant is eligible for the subsidy.` vs `The applicant is not eligible for the subsidy.`
- **`neg_02` (permission)**: EN cosine = **`0.9107`** | `Commercial use of this facility is permitted.` vs `Commercial use of this facility is prohibited.`
- **`neg_03` (obligation)**: EN cosine = **`0.9266`** | `Submitting an identity document is required.` vs `Submitting an identity document is optional.`
- **`neg_04` (refund)**: EN cosine = **`0.911`** | `The application fee is refundable.` vs `The application fee is non-refundable.`
- **`neg_05` (timing)**: EN cosine = **`0.9498`** | `Payment must be completed before the deadline.` vs `Payment must be completed after the deadline.`
- **`neg_06` (inclusion)**: EN cosine = **`0.9295`** | `Taxes are included in the total fee.` vs `Taxes are excluded from the total fee.`

## 3. Real Numeric Mismatches Caught by Value Watch
- Caught `3/3` diagnostic value pairs (`₹5,000` vs `₹500`, `5%` vs `50%`, `30 days` vs `90 days`) and `30` EN–HI literal differences in `IN22-Gen` (e.g. `in22_gen_test_0054`: `March 2020` vs `मार्च 2022`).
