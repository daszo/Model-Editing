# Research update and direction, November 2026

**Decision (25 Nov 2026): go fully with Option A.** Option B (MOSE vs DOME's
additive operator) is dropped. Timeline: `gantt-option-a.drawio`, 25 Nov 2026
to 24 Jan 2027, 3 research days a week, targeting SIGIR 2027 (abstract 14 Jan,
paper 21 Jan) with an arXiv post afterwards. Regenerate the chart with
`python3 planning/make_gantt.py`.

The text below is the update as written. Only Markdown formatting (bold
labels, bullet lists) was added; the wording is unchanged.

---

I have not been able to reproduce the DOME results (Zhang et al., 2026) so far. The released code crashes at the editing step. After fixing it, the method does learn some of the new documents: with a tuned λ, Recall@10 on new documents goes from 0.003 to 0.148 after one round of 1,000 documents, while Recall@10 on the original documents drops only from 0.804 to 0.778. The paper reports 0.880 on new documents, though. Part of this gap is probably my implementation. The released code edits a single layer per docID position, whereas the paper (Eq. 11) spreads each update over five layers, so what I ran is not quite the method as described.z

MOSE (Xu et al., 2026) does not learn the new documents at all in this setup, whatever λ I use. The likely reason is that MOSE can only rotate the weights, and the targets DOME produces are 1.4 to 1.85 times longer than the model's current outputs, which a rotation cannot reach.

I have asked Zihan for the updated code and will try MOSE with smaller targets spread over several layers, as is done in its own paper.

I have decided on two possible directions for this research: Option A or Option B.

**Main RQ.** Do layer-localization and edit-application findings from LLM knowledge editing transfer to model editing in generative retrieval (GR; Tay et al., 2022)?

**RQ1 (core).** Do golden layers (Datta et al., 2026) exist in GR models, and can Layer Gradient Analysis (LGA) identify them without performing edits?

- RQ1a: Does a single fixed decoder layer achieve editing performance that is statistically indistinguishable from, or close to, editing each query at its own optimal layer?
- RQ1b: Does the golden layer selected on a small proxy set of edits (10%) generalize to unseen edits (90%)?
- RQ1c: Does LGA select layers that match or exceed DOME's patching-based layer selection and random selection, at lower cost than a brute-force layer sweep?
- RQ1d: Does editing a single golden layer match the editing performance of DOME's default multi-layer block (layers 14 to 18 in the paper)?
- RQ1e: Does the layer that maximizes edit success also preserve retrieval on the original corpus, or do the two objectives select different layers?

**RQ2, Option A.** In sequential editing, does cycling edits across the top-k golden layers reduce degradation compared to repeatedly editing a single layer?

- RQ2a: Does repeatedly editing a single golden layer degrade editing performance and retrieval on the original corpus as the number of edit rounds increases?
- RQ2b: Does cycling edits across the top-k golden layers retain earlier edits and original-corpus retrieval better than fixed-layer editing after N rounds?
- RQ2c: Does cycling lower per-round edit success, since edits are applied to layers other than the single best one?
- RQ2d: How does the effect of cycling change with the number of cycled layers k?

**RQ2, Option B.** Does MOSE outperform DOME's additive edit operator, and how does this depend on edit batch size?

- RQ2a: Does the editing performance of DOME's additive operator decrease as the number of edits per batch increases?
- RQ2b: At a fixed batch size, does MOSE achieve higher edit success and original-corpus retrieval than DOME's additive operator?
- RQ2c: At which batch size, if any, does the better-performing operator switch from MOSE to the additive operator, or the reverse?
- RQ2d: How much additional edit time does MOSE require per batch compared to the additive operator, relative to its performance difference?

**Test bed:** DOME on T5-base or T5-large (Raffel et al., 2020), depending on my correspondence with Zihan, on NQ (Kwiatkowski et al., 2019), and also MS MARCO (Nguyen et al., 2016) if T5-large is used. Baselines: original DOME and incremental fine-tuning (cf. Mehta et al., 2023).

**Future work:** gradient-based delta generation, DocID-structure effects, prefix interference, DocID-aware editors.

I have cut down the research questions quite a bit; however, I have a hard time deciding between the two options. I would like to do Option B, as I have already invested time in it. However, because I have early signs that MOSE's rotation might not work in this setup, it may be wise to pivot to Option A. To be sure that Option B does not work, I can implement MOSE's residual generation and layer selection to verify it would not work and base my decision on that.

I would also really like to finish the research before applying to the master in April, so that I can include it in my motivation. I am not sure whether that is feasible with my hardware. I looked at the WWW 2027 workshops (submission 4 January, decision 1 February), but I am not sure that is realistic, as I work part-time on this research. The next option is SIGIR 2027 (abstract 14 January, paper 21 January, decision 5 April). That gives me roughly two and a half extra weeks; since the decision comes after April, I would post the paper on arXiv so I can refer to it in my application.

I would appreciate your guidance on how to proceed. Concretely:

1. Which option, A or B, would you prioritize?
2. Is a WWW workshop or a SIGIR submission more realistic for this scope?
3. Would it be possible to get access to UvA compute resources for this project?

## References

Datta, S., Liu, H., & Chhabra, A. (2026). Golden layers and where to find them: Improved knowledge editing for large language models via layer gradient analysis. arXiv. https://doi.org/10.48550/arXiv.2602.20207

Kwiatkowski, T., Palomaki, J., Redfield, O., Collins, M., Parikh, A., Alberti, C., Epstein, D., Polosukhin, I., Devlin, J., Lee, K., Toutanova, K., Jones, L., Kelcey, M., Chang, M.-W., Dai, A. M., Uszkoreit, J., Le, Q., & Petrov, S. (2019). Natural Questions: A benchmark for question answering research. Transactions of the Association for Computational Linguistics, 7, 452-466. https://doi.org/10.1162/tacl_a_00276

Mehta, S. V., Gupta, J., Tay, Y., Dehghani, M., Tran, V. Q., Rao, J., Najork, M., Strubell, E., & Metzler, D. (2023). DSI++: Updating transformer memory with new documents. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing. Association for Computational Linguistics. https://aclanthology.org/2023.emnlp-main.510/

Nguyen, T., Rosenberg, M., Song, X., Gao, J., Tiwary, S., Majumder, R., & Deng, L. (2016). MS MARCO: A human generated machine reading comprehension dataset. arXiv. https://doi.org/10.48550/arXiv.1611.09268

Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., & Liu, P. J. (2020). Exploring the limits of transfer learning with a unified text-to-text transformer. Journal of Machine Learning Research, 21(140), 1-67.

Tay, Y., Tran, V. Q., Dehghani, M., Ni, J., Bahri, D., Mehta, H., Qin, Z., Hui, K., Zhao, Z., Gupta, J., Schuster, T., Cohen, W. W., & Metzler, D. (2022). Transformer memory as a differentiable search index. Advances in Neural Information Processing Systems, 35.

Xu, H.-X., Ma, J.-Y., Peng, Z., Sun, Y., Ling, Z.-H., & Gu, J.-C. (2026). Multiplicative orthogonal sequential editing for language models. Proceedings of the AAAI Conference on Artificial Intelligence, 40. https://ojs.aaai.org/index.php/AAAI/article/view/40707

Zhang, Z., Wang, Z., Ma, X., Wang, S., Yin, D., Xin, X., Ren, P., de Rijke, M., & Ren, Z. (2026). Model editing for new document integration in generative information retrieval. In Proceedings of the ACM Web Conference 2026 (WWW '26). ACM. https://doi.org/10.1145/3774904.3792178
