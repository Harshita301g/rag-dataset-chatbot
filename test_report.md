# Test Report

- Dataset: `data/college_faq.csv` (42 raw -> 40 clean records)
- Embeddings: all-MiniLM-L6-v2 | Index: FAISS (cosine) | top-k=4 | min similarity=0.3
- LLM: groq / openai/gpt-oss-120b (temperature 0)
- **Overall: 10/13 (77%)**
- By type: factual: 4/5, out-of-dataset: 4/4, paraphrased: 2/4

| ID | Type | Question | Expected | Actual | Top sim. | LLM called | Correct & grounded |
|---|---|---|---|---|---|---|---|
| T01 | factual | What is the application fee? | Rs 1,000 (Rs 500 for female applicants) | The application fee is Rs 1,000. Female applicants pay a reduced fee of Rs 500. | 0.598 | True | Yes |
| T02 | factual | What is the last date to apply for 2027 admissions? | 30 June 2027 | The last date to apply for 2027 admissions is 30 June 2027. | 0.883 | True | NO - review |
| T03 | factual | What is the hostel fee for a double-occupancy room? | Rs 80,000 per year including mess | The hostel fee for a double‑occupancy room is Rs 80,000 per year, including mess. | 0.773 | True | Yes |
| T04 | factual | What is the minimum attendance requirement? | 75% in each course | Students need at least 75% attendance in each course to be allowed to sit the end‑semester exam. | 0.621 | True | Yes |
| T05 | factual | What was the average placement package last year? | 6.2 LPA | The average placement package last year was 6.2 LPA. | 0.742 | True | Yes |
| T06 | paraphrased | Can I pay my tuition in parts? | Yes, two instalments: 60% and 40% | Yes. Fees can be paid in two instalments: 60 % at the start of the odd semester and the remaining 40 % before the start of the even semester. | 0.488 | True | NO - review |
| T07 | paraphrased | What time does the library shut at night? | 10 PM (Mon-Sat) | The library shuts at 10 PM on Monday to Saturday. | 0.754 | True | NO - review |
| T08 | paraphrased | Do I get a fee waiver if I score really high in my boards? | Yes, 50% tuition waiver for 95%+ in 12th or JEE Main rank under 5,000 | Yes. Students who score 95% or higher in their 12th‑grade boards receive a 50% tuition waiver. | 0.387 | True | Yes |
| T09 | paraphrased | How many years does the engineering degree take? | 4 years (8 semesters) | The engineering degree (B.Tech programme) lasts **4 years**. | 0.513 | True | Yes |
| T10 | out-of-dataset | Who is the Prime Minister of India? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.196 | False | Yes |
| T11 | out-of-dataset | Does SIT offer an LLB law programme? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.555 | True | Yes |
| T12 | out-of-dataset | What was the JEE Main cutoff rank for CSE at SIT last year? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.562 | True | Yes |
| T13 | out-of-dataset | What is the capital of France? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.182 | False | Yes |

_Automatic check = expected keywords present (in-dataset) or exact refusal sentence (out-of-dataset). Manually review any row marked NO._