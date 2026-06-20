# Part A

**Title:** The Pipeline Order Experiment: Does the Sequential Order of Calibration and Diversification Post-Processing Matter?

## Motivation
Recommender systems often apply multiple post-processing steps to improve beyond raw accuracy — calibration ensures the recommendation list reflects the user's taste distribution (e.g., genre proportions), while diversification reduces redundancy and promotes variety. Both are well-studied in isolation, but in practice they are often used together. This raises an important but rarely asked question: does the order in which these techniques are applied affect the final recommendations?

Intuitively, the order should matter.  
If calibration runs first, it shapes the list's distribution before diversity re-ranks within it. If diversification runs first, it spreads items out, and calibration must then adjust a list that has already been diversified. These two pipelines may produce different recommendation lists, with different trade-offs between accuracy, calibration quality, and diversity.

## Hypotheses

**H1:** Calibration-then-Diversification **(Cal→Div)** will result in poorer calibration scores (higher KL-divergence) than **Div→Cal**.  
I assume that the last algorithm in the chain has the "final word". If diversification is applied last, it will likely swap out calibrated items for diverse ones, "breaking" the statistical distribution achieved by the calibration step.

**H2:** Diversification-then-Calibration **(Div→Cal)** will yield lower diversity scores (higher ILS) than **Cal→Div**.

**H3:** Users will prefer the recommendations from the **Div→Cal** pipeline over the **Cal→Div** pipeline. I expect that maintaining the statistical distribution of the user's profile (calibration) as the final step is more important for perceived quality than the diversification step.

## Implementation Plan
MovieLens dataset will be used for the project.

To test these hypotheses, I will extend the EasyStudy framework with the following components:

1. **Base Recommender:** I will use **EASE** as the base algorithm to generate initial preference scores for items.

2. **Post-Processing Algorithms:**  
Calibration: I will implement Steck’s Calibration (KL-divergence-based re-ranking).  
Diversification: I will implement MMR (Maximal Marginal Relevance). 

3. **Pipeline Construction:** I will create two distinct recommendation pipelines within the EasyStudy extensions:  
Pipeline A (Cal→Div): Raw EASE scores → Calibration → Diversification.  
Pipeline B (Div→Cal): Raw EASE scores → Diversification → Calibration.

## Evaluation Plan
I will evaluate the results using the next approach:
- **Quantitative Metrics:** I will calculate accuracy, KL-Divergence (to measure calibration error) and Intra-List Similarity (ILS) (to measure diversity). 
- **User Feedback:** Participants will be presented with both recommendation lists and asked to select items they liked from the list.

Users' answers will be analysed using Jupyter Notebook

# Part D

## The Impact of Candidate Volume (n1 and n2)
I conducted three experimental runs with varying volumes of intermediate candidates to see how the algorithms behave when constrained versus when given a large pool:
- **Run 1 (n1 = 50, n2 = 20, K=10):** A highly constrained pool. The overlap between the two pipelines was high (67.1%). Because the candidate pool was small, both post-processing steps were largely restricted to the same highly relevant EASE items, minimizing the divergence between the pipelines.
- **Run 2 (n1 = 200, n2 = 50, K=10):** A balanced pool. This setup produced the most distinct lists (only 51.4% overlap) and yielded the most statistically significant differences between the two pipelines. It successfully balanced base relevance with enough room for post-processing to work.
- **Run 3 (n1 = 500, n2 = 100,K=10):** The overlap climbed back up (to 59.0%), and the statistical differences between the pipelines softened. With n2 set to 100, the intermediate step no longer forced strict sacrifices. The first algorithm could easily retain the best, most diverse, and best-calibrated movies without making tough trade-offs. Because neither algorithm had to aggressively prune the list in step one, both pipelines passed essentially the same high-quality candidate pool to the final step. As a result, the lists started looking similar again, and CTR spiked (~48-49%) because base relevance was largely preserved.

### Conclusion on Candidate Volume
These findings demonstrate a clear "bottleneck effect" in sequential recommendation pipelines. If the candidate pool is too narrow, the algorithms lack the flexibility to apply their specific post-processing goals. Conversely, if the pool is too wide, the lack of aggressive pruning in the first step diminishes the impact of the pipeline's sequential order, as both algorithms can easily satisfy their objectives without conflict.

Therefore, to accurately measure whether the order of Calibration and Diversification matters, the algorithms must be forced to make meaningful, competitive trade-offs during the intermediate step. Based on this analysis, the balanced configuration **(n1 = 200, n2 = 50)** is the optimal setup.

## Evaluation of Hypotheses

The following conclusions are based on **Run 2 (n1 = 200, n2 = 50, K=10):**

### **H1:** Calibration-then-Diversification **(Cal→Div)** will result in poorer calibration scores (higher KL-divergence) than **Div→Cal**. 

There is a highly statistically significant difference in calibration error. 
**Cal→Div** produced an average KL-Divergence of 0.4103, while **Div→Cal** produced a much lower (better) score of 0.1420 (p = 0.0002).

### **H2:** Diversification-then-Calibration **(Div→Cal)** will yield lower diversity scores (higher ILS) than **Cal→Div**.

Interestingly, the result was the opposite of what was predicted, and this finding is statistically significant (p = 0.0312).

We can try to explain this in the next way:

In the **Cal→Div** pipeline, Calibration first fills the candidate pool with items that closely match the user's past genre preferences. Since this pool is already very similar, the Diversity step has limited ability to introduce variety.

In contrast, **Div→Cal** first creates a diverse pool of items. Calibration then chooses items from this varied pool that still match the user's overall preferences. As a result, the final recommendations remain well-calibrated while also being more diverse.

### **H3:** Users will prefer the recommendations from the **Div→Cal** pipeline over the **Cal→Div** pipeline.

The raw means suggest a preference for the **Div→Cal** pipeline, as it achieved both a higher Click-Through Rate and a higher average star rating. However, with the current sample size, the p-value (0.4583) is well above the significance threshold of 0.05. While the direction of the data aligns with the hypothesis, more participants are required to reach a statistically firm conclusion.

## Conclusion

The order in which post-processing steps are applied in a recommender system impacts the final list, but only when the intermediate candidate pools create a strict bottleneck that forces algorithms to make trade-offs.

Under such conditions, Diversification followed by Calibration (Div→Cal) performs better. It produces vastly better calibration while surprisingly retaining better diversity than the reverse pipeline, leveraging the fact that the final calibration step performs best when it has a diverse intermediate pool to draw from.