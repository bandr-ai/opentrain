"""Decision evals: re-sample the agent's next turn at real decision points under two versions of its prompt.

A case is a chat cut just before the agent spoke at a decision point (a job ended, a comparison came back,
something failed, a plan is due): the transcript up to there, the facts that point had (money spent, whether
the plan was approved, whether an eval result was in view) and what the agent actually said next.

``cases``   cut cases from a project's chats (read-only) or load the seed set
``run``     sample the next turn for each case under arm A and arm B (tools offered, never executed)
``labels``  a rule checklist per sample: is it a clear brief, does it keep the spending and claim rules
``judge``   optional blind pairwise judge (costs model calls; off by default)
``stats``   paired comparison across cases: bootstrap interval, sign-flip permutation test, Holm correction
``verdict`` pass / no-change / inconclusive / regression, per label and overall
``pairs``   pair cases: two fixtures differing in one fact and the decision change it should cause (the
            counterfactual pack P01-P08), scored by deterministic labellers; no model calls
"""
