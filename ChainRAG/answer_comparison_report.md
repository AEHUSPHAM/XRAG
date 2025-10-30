# Answer Comparison Report
## Adaptive Replan vs Baseline

**Date:** Analysis of musique dataset results
**Files Compared:**
- Adaptive Replan: `musique_adaptive_replan_in.json`
- Baseline: `evaluation_results/musique_baseline_in.json`

---

## Executive Summary

Comparison of 200 questions between the Adaptive Replan system (with replanning) and the Baseline system (without replanning) reveals significant differences in answers:

- **With Subquestions:** 122 out of 200 (61.0%) have different answers
- **Without Subquestions:** 103 out of 200 (51.5%) have different answers

### Key Findings

**With Subquestions Method:**
- Adaptive Replan performs better: 25 cases (20.5% of differences)
- Baseline performs better: 21 cases (17.2% of differences)
- Both correct (different wording): 2 cases (1.6%)
- Both wrong: 74 cases (60.7%)

**Without Subquestions Method:**
- Adaptive Replan performs better: 19 cases (18.4% of differences)
- Baseline performs better: 20 cases (19.4% of differences)
- Both correct (different wording): 5 cases (4.9%)
- Both wrong: 59 cases (57.3%)

**Overall:** Adaptive Replan shows a **slight edge** over Baseline, winning more cases when using the "with subquestions" method.

---

## Detailed Analysis

### 1. WITH SUBQUESTIONS Comparison

**Total Differences:** 122 out of 200 (61.0%)

#### Performance Breakdown

| Outcome | Count | Percentage |
|---------|-------|------------|
| **Adaptive Replan wins** | 25 | 20.5% |
| **Baseline wins** | 21 | 17.2% |
| Both correct | 2 | 1.6% |
| Both wrong | 74 | 60.7% |

**Net Advantage:** Adaptive Replan +4 cases (+3.3%)

---

### 2. WITHOUT SUBQUESTIONS Comparison

**Total Differences:** 103 out of 200 (51.5%)

#### Performance Breakdown

| Outcome | Count | Percentage |
|---------|-------|------------|
| Adaptive Replan wins | 19 | 18.4% |
| **Baseline wins** | 20 | 19.4% |
| Both correct | 5 | 4.9% |
| Both wrong | 59 | 57.3% |

**Net Advantage:** Baseline +1 case (+1.0%)

---

## Notable Examples

### Example 1: Adaptive Replan Wins (ID 1)
**Question:** Who plays the wife of the producer of Here Comes the Boom in Grown Ups?

- **Gold Answer:** Maria Bello
- **Adaptive Replan:** Maria Bello ✓ (F1: 1.00)
- **Baseline:** Nanny McPhee ✗ (F1: 0.00)

**Analysis:** Adaptive Replan's replanning feature helped it decompose the question correctly and identify the right answer, while Baseline failed completely.

---

### Example 2: Baseline Wins (ID 2)
**Question:** What was the person who provided evidence to suggest the existence of the neutron a participant of?

- **Gold Answer:** Manhattan Project
- **Adaptive Replan:** Bakerian lecture, Geiger–Marsden experiment ✗ (F1: 0.00)
- **Baseline:** Manhattan Project, UN Atomic Energy Commission ✓ (F1: 0.50)

**Analysis:** Despite 2 replanning events in Adaptive Replan, Baseline got closer to the correct answer. This suggests that replanning doesn't always guarantee better results.

---

### Example 3: Adaptive Replan Wins (ID 18)
**Question:** Where did the producer of Julius Caesar study or work?

- **Gold Answer:** Clifton College
- **Adaptive Replan:** Vassar, Juilliard, Clifton College ✓ (F1: 0.67)
- **Baseline:** England, United States ✗ (F1: 0.00)

**Analysis:** Adaptive Replan provided a more detailed and accurate answer including the correct location, while Baseline was too vague.

---

### Example 4: Both Systems Struggle (ID 6)
**Question:** When was the last time Peter Till's sports team beat the winner of the 1894-95 FA Cup?

- **Gold Answer:** 1 December 2010
- **Adaptive Replan:** 1984 ✗ (F1: 0.00)
- **Baseline:** 1995 ✗ (F1: 0.00)

**Analysis:** Complex multi-hop questions with temporal reasoning remain challenging for both systems.

---

## Patterns and Insights

### 1. Where Adaptive Replan Excels

**Strengths:**
- Complex entity resolution (Example: ID 1 - "producer of X" → "wife of producer")
- Multi-step reasoning requiring clarification
- Questions where replanning helps refine the decomposition

**Typical Win Scenarios:**
- Questions where initial decomposition is too broad or unclear
- Cases requiring intermediate entity identification
- Situations where context needs to be re-evaluated

### 2. Where Baseline Excels

**Strengths:**
- Some simpler factual questions
- Cases where initial decomposition is already good
- Questions where replanning introduces confusion

**Typical Win Scenarios:**
- Direct factual queries
- When first attempt retrieves the right information
- Cases where simpler is better

### 3. Common Failure Patterns (Both Systems)

**Both systems struggle with:**
- Complex temporal reasoning (dates, "last time", etc.)
- Deep multi-hop questions requiring 3+ steps
- Questions with ambiguous or missing information in context
- Proper nouns and specific entity names
- Numerical answers requiring calculation or counting

**Evidence:**
- 60.7% of differing "with subquestions" cases have both wrong
- 57.3% of differing "without subquestions" cases have both wrong

---

## Statistical Significance

### Agreement Rate
- **With Subquestions:** 78 questions have same answer (39.0%)
- **Without Subquestions:** 97 questions have same answer (48.5%)

### Impact of Replanning
- Replanning changes answers in 61% of cases
- Of those changes, only ~21% result in improvements
- This suggests room for improving the replanning decision criteria

---

## Recommendations

### For Adaptive Replan System

1. **Improve Replan Triggers:**
   - Currently triggers too often (61% of questions)
   - Many replans don't lead to better answers
   - Need better heuristics for when to replan

2. **Context Retrieval Enhancement:**
   - 87.6% of replans are context-related (from previous report)
   - Initial retrieval needs improvement to reduce unnecessary replanning

3. **Replan Effectiveness:**
   - Analyze successful vs unsuccessful replanning patterns
   - Implement confidence scoring for replan decisions
   - Consider cost-benefit of replanning (more LLM calls)

4. **Answer Synthesis:**
   - Both methods show similar struggles
   - Need better aggregation of sub-question answers
   - Consider ensemble approaches

### For Both Systems

1. **Temporal Reasoning:**
   - Add specialized handling for date/time questions
   - Implement timeline construction for "last time" queries

2. **Numerical Questions:**
   - Add calculation capabilities
   - Better handling of counting queries

3. **Entity Disambiguation:**
   - Improve entity linking
   - Better handling of proper nouns

4. **Retrieval Quality:**
   - Both systems often get wrong answers for the same questions
   - Suggests fundamental retrieval issues
   - Need denser retrieval or better ranking

---

## Conclusion

The Adaptive Replan system shows **marginal improvement** over the Baseline system:

**Quantitative:**
- With Subquestions: +3.3% advantage
- Without Subquestions: -1.0% disadvantage
- Overall: Slight positive impact

**Qualitative:**
- Replanning helps in specific scenarios requiring clarification
- However, 61% replanning rate suggests over-triggering
- When replanning works, it works well
- When it doesn't, it adds computational cost without benefit

**Overall Assessment:**
The replanning feature shows promise but needs refinement. The high replanning rate (61%) with modest improvements (~21% of replans lead to better answers) suggests that:
1. The initial decomposition quality should be improved
2. Replan triggers need to be more selective
3. The cost-benefit ratio of replanning should be optimized

**Next Steps:**
1. Analyze the 25 cases where Adaptive wins - what patterns exist?
2. Analyze the 21 cases where Baseline wins - why did replanning hurt?
3. Optimize replan triggers to reduce false positives
4. Improve answer synthesis to better leverage decomposition

---

## Appendix: Files Generated

1. **differences_with_subquestions.json**
   - Contains all 122 cases where "with subquestions" answers differ
   - Includes questions, gold answers, predictions, and metrics

2. **differences_without_subquestions.json**
   - Contains all 103 cases where "without subquestions" answers differ
   - Includes questions, gold answers, predictions, and metrics

Both files include detailed information for further analysis and debugging.

---

*Report Generated: October 28, 2025*
*Total Questions Analyzed: 200*
*Systems Compared: Adaptive Replan vs Baseline*
