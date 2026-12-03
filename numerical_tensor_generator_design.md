# A constraint-preserving generator for numerical tensor failures

## Document status and purpose

This is a proposed design for a substantial open-source tool in numerical computing, software testing, and constrained optimization. It explains the scientific problem, the intended product, the algorithms, the numerical contracts, the implementation, and the evidence needed to establish an improvement over existing tools.

The software described here has not been benchmarked. API names, command names, schemas, package organization, timelines, and numerical settings are design proposals unless Section 30 records them as decided. The package and command name is **tensorcrucible**, imported as `tc`. Implementation status and decisions are tracked in Section 30.

The broad product is a generator of mathematically valid, difficult numerical inputs. An initial implementation can establish its shared engine through a small collection of complete workflows, then expand to the full supported domain.

The central contribution remains a hypothesis. Existing work already covers floating-point error search, tensor fuzzing, and controlled matrix generation. A useful new system must demonstrate an algorithmic or practical advantage across a meaningful collection of supported problems. Sources and their implications appear in Sections 5 and 29.

## Contents

1. The idea in one page
2. The underlying problem
3. Intended users and concrete workflows
4. What the Jacobik analogy contributes
5. Prior work and the proposed opening
6. Product scope and compatibility
7. Formal problem statement
8. Numerical semantics and reference results
9. Accuracy measures and case classification
10. Input families and validity-preserving representations
11. Casting, feasibility, and coupled constraints
12. Candidate generation and search
13. Working examples
14. Failure reduction and diversity
15. System architecture
16. Proposed Python API
17. Proposed command-line workflow
18. Case artifacts and reproducibility
19. Performance engineering
20. Correctness testing
21. Benchmark design and meaningful improvements
22. Implementation stack and repository organization
23. Development roadmap and decision gates
24. Risks, limitations, and unresolved questions
25. Mathematical and engineering prerequisites
26. Definition of a substantial release
27. First implementation session
28. Glossary
29. Sources and further reading
30. Implementation decisions and status

## 1. The idea in one page

A user gives the tool a numerical implementation, an input domain, and an accuracy contract. The tool generates valid inputs, evaluates the implementation, and searches for cases where its result is unusually inaccurate, fails unexpectedly, or violates an explicitly declared numerical requirement.

For example, a library developer might request symmetric positive-definite matrices with a prescribed range of eigenvalues, test a low-precision Cholesky routine, and receive a collection of reproducible cases with large normalized reconstruction residuals.

The output contains the actual input arrays, the implementation result, the reference or residual computation, the measured constraint values, the execution configuration, and a standalone replay script.

Three capabilities define the product.

1. **Controlled generation.** Users can request numerical properties that matter to their operation, including conditioning, rank, positivity, normalization, spectrum, sparsity, and magnitude ranges, wherever the supported family can express them.
2. **Directed search.** The generator uses feedback from the tested implementation to find more revealing inputs than an equally expensive valid random sample.
3. **Actionable results.** Each retained case can be replayed and inspected, with an explanation of which contract it violates and how confidently the reference was evaluated.

A successful release could support reductions, matrix products, decompositions, linear solves, and normalization operations using reusable input families. Supporting a particular family-operation-backend combination requires its own declared contract.

The software can also be useful as a controlled data generator when users only want valid inputs. Error search is the main differentiating capability.

### A representative user request

> Generate 64 by 64 symmetric positive-definite matrices whose realized condition numbers are between 30 and 100. Test this float32 solver under its documented execution mode. Search for large backward error for ten minutes. Return diverse cases and smaller reproductions where possible.

The tool reports what it found within the budget. A search that finds no failure supports a bounded empirical result over the explored cases. A mathematical guarantee requires an additional proof or verification procedure.

## 2. The underlying problem

Numerical software has an unusually large correctness domain. Shapes and dtypes establish only part of that domain. The arrangement, scale, correlation, sign, rank, and conditioning of the values can substantially change an algorithm's behavior.

A matrix assembled from ordinary Gaussian samples may be easy for one implementation. Another matrix with the same dimensions and similar entry magnitudes can expose cancellation, loss of orthogonality, unstable pivoting, or a problematic reduction order.

Users often face four difficulties.

| Difficulty | Consequence for testing |
| --- | --- |
| Inputs must satisfy coupled mathematical constraints | Independent random values can produce irrelevant or invalid cases |
| Difficult cases occupy a small part of the valid domain | Large numbers of ordinary tests can miss them |
| Correct floating-point outputs depend on a declared execution contract | A difference between two implementations needs interpretation |
| Large failing tensors are hard to understand and share | Developers need reduction, provenance, and an explanation |

The project addresses these difficulties through the combination of constrained generation, feedback-guided search, and operation-specific numerical validation.

The value to a researcher is the ability to ask a controlled question. For example, keeping a matrix's spectrum fixed while searching its orientation lets the user explore sensitivity to entry arrangement without simultaneously allowing its condition number to grow.

## 3. Intended users and concrete workflows

### Numerical library maintainers

A maintainer implementing a new decomposition can generate controlled matrices, run its accuracy contract, and save difficult cases as regression tests. A library upgrade can replay the same arrays and settings.

### GPU kernel developers

A developer implementing a reduction, matrix product, softmax, or attention primitive can test combinations of dimensions, ranges, value patterns, layouts, and precision settings. The tool records the reduction and accumulation semantics whenever they are known.

### Compiler researchers

A researcher can provide two compiled versions of the same computation, search for inputs producing large differences, then evaluate the candidate using an independent reference. The compilation flags and generated binaries become part of the case record.

### Scientific application developers

An application author can specify input properties observed in a real workload and generate difficult neighboring cases. This can expose sensitivity before a new solver or precision setting is adopted.

### Researchers studying numerical reliability

A researcher can compare search methods using a public set of operators, input families, and accuracy contracts. The tool supplies generation, validation, replay, and budget accounting through one interface.

### Example end-to-end workflow

1. Wrap a matrix solve implementation as a callable.
2. Define the matrix and right-hand-side constraints.
3. Select a backward-error score and a stronger reference for shortlisted cases.
4. Run generation and search.
5. Review candidate cases that survive reference confirmation.
6. Reduce selected cases while checking both the constraints and the failure condition.
7. Export a regression test or an issue-ready artifact.

## 4. What the Jacobik analogy contributes

The Jacobik README supplied in the conversation describes several ideas worth borrowing at the design level.

| Jacobik design element | Corresponding idea in this project |
| --- | --- |
| Declare a metal, geometry, ligands, and binding information | Declare an operator, input family, precision, and numerical contract |
| Enumerate supported discrete configurations | Enumerate selected shapes, layouts, dtypes, masks, and seed families |
| Optimize geometry through valid degrees of freedom | Search parameters whose transformations preserve mathematical structure |
| Rank generated structures | Rank candidates by confirmed numerical severity and diversity |
| Record production settings and reproducibility information | Export exact arrays, backend settings, search configuration, and reference evidence |
| Distinguish different stages of refinement | Distinguish screened, confirmed, replayed, and reduced cases |

Jacobik's scope is defined by the configuration problem it supports. Similarly, this project should publish a precise compatibility table and guarantees for every supported input family.

For continuous tensor values, finite sampling does not establish exhaustive coverage. The tool can exhaustively enumerate a declared finite set of discrete choices while conducting a budgeted search over the numerical parameters.

Any description of completeness must identify the exact finite space being enumerated. General tensor-domain completeness would require a much stronger result.

## 5. Prior work and the proposed opening

### What already exists

| Tool or line of work | Established capability | Implication for this proposal |
| --- | --- | --- |
| FPGen | Uses symbolic execution and floating-point inaccuracy checks to find inputs causing large errors, including matrix and statistics computations | General numerical error input generation has substantial prior art |
| CIGEN | Searches for inputs and input ranges producing compiler-induced numerical inconsistencies | Compiler differential testing is an established neighboring direction |
| S3FP | Uses guided random testing to find high-error floating-point inputs | A search implementation needs stronger baselines than uniform sampling alone |
| Predoo | Provides precision-error-guided fuzzing for deep-learning operators | Operator-level precision fuzzing is already a direct competitor |
| FuMi | Uses tensor perturbations and runtime checks to investigate precision in deterministic ML layers | Runtime operator testing and tensor perturbation already have dedicated tools |
| gpuemu | Op-schema-aware fixed value distributions (boundary, regular, adversarial), fp64 CPU reference with calibrated per-op tolerances, exact input snapshots, portable reproducer JSON, test-case minimization; covers matmul, softmax, attention | Kernel validation, replay, and shrinking are established. Windows support is listed as planned |
| Input-generation study for tensor kernels (arXiv 2606.27396, 2026) | Compares seven fixed input strategies on gpuemu; adversarial values reach 99% recall with 94% false positives on correct controls, attributed to the oracle | Input strategy studies exist for elementwise and attention kernels; oracle quality is a measured weakness |
| NNSmith | Generates valid tensor programs and searches for suitable numerical inputs for compiler differential testing | Validity-aware tensor-program generation is already established |
| ACETest, ConFL | Extract operator input constraints from source code to generate valid DL operator inputs | Constraint-aware DL operator testing exists for shape and attribute constraints |
| DELA, PI-detector | Detect errors induced by large condition numbers by perturbing operations, including tests on nearly singular matrices | Condition-number-guided error detection is established at the operation level |
| LAPACK DLATMS | Generates test matrices with controlled spectra and structural settings | Fixed spectra, conditioning, and structured random matrix generation are established techniques |

These descriptions establish overlap. They do not establish that every implementation lacks a particular constraint, extension point, or optimization. Before a public novelty claim, inspect the relevant code, supported configurations, and later work, then run compatible baselines. [FPGen](https://web.cs.ucdavis.edu/~rubio/includes/icse20.pdf) · [CIGEN](https://web.cs.ucdavis.edu/~rubio/includes/ics24.pdf) · [S3FP](https://github.com/soarlab/S3FP) · [Predoo](https://github.com/predoodl/predoo) · [FuMi](https://doi.org/10.1145/3734866) · [NNSmith](https://github.com/ise-uiuc/nnsmith) · [DLATMS](https://www.netlib.org/lapack/explore-html/da/d00/dlatms_8f_source.html)

### The proposed contribution

The central hypothesis is that **searching through representations and transformations that preserve input structure can find relevant numerical failures more efficiently than less structured perturbation or rejection-based methods**.

For this hypothesis to become a substantial tool contribution, the shared engine should work across several mathematical families and several operation families.

Potential contributions include the following.

- New proposal mechanisms that preserve coupled constraints and remain effective after dtype conversion.
- Search strategies that adapt to expensive GPU evaluations and several numerical regimes.
- A reduction algorithm that preserves both a failure and the mathematical conditions under which it matters.
- Reliable, scalable screening with stronger confirmation for important candidates.
- A common artifact format that connects generated cases to existing numerical testing workflows.

A polished interface makes those contributions accessible. The search method and numerical rigor determine whether the tool substantially advances existing capability.

### Gap check, 2026-12-01

Checked at README, abstract, and paper level for gpuemu, Predoo, NNSmith, and arXiv 2606.27396. Source code was not inspected.

Already covered elsewhere:

- Precision-error-guided operator fuzzing (Predoo, FuMi).
- fp64-reference kernel checking with snapshots, replay, and minimization (gpuemu).
- Fixed-spectrum structured matrix generation (DLATMS).
- Error-inducing input search for floating-point programs (FPGen, S3FP, DELA).

Not found in any checked source:

1. Feedback-guided search inside a constrained mathematical family using structure-preserving moves.
2. Decompositions and solves (Cholesky, QR, SVD, linear solve) as search targets.
3. Operation-specific oracles such as backward error, with an explicit reference confidence level.
4. Validation of realized inputs after low-precision casting.

The edge is the combination of these four, not any single component. Still unread: Predoo source, gpuemu companion paper arXiv 2606.20128, and tolerance calibration paper arXiv 2607.16228, which may overlap with item 3.

### Evidence status

| Statement | Current status |
| --- | --- |
| Numerical error generators and structured matrix generators exist | Supported by the sources above |
| No checked tool combines constrained-family search, decomposition targets, backward-error oracles, and realized-input validation | Supported at README and abstract level; code-level review pending |
| The proposed combined system is useful in principle | Supported by the concrete workflows, still requiring user feedback |
| Its search will outperform strong baselines | Unproven hypothesis |
| It will find previously unknown library bugs | Unproven outcome |
| It can support a broad product through reusable families and operators | Architectural proposal |
| It has global worst-case guarantees | Requires a separate verification method for a bounded supported domain |

## 6. Product scope and compatibility

The intended product is broad within numerical input generation and numerical testing.

### Target input families

- Dense real vectors and tensors with range and norm constraints.
- Dense matrices with controlled singular values.
- Symmetric and Hermitian matrices with controlled eigenvalues.
- Positive-definite matrices and covariance-like inputs.
- Orthogonal and unitary matrices.
- Probability vectors and tensors with declared normalization axes.
- Sparse matrices with supported pattern, value, and rank constraints.
- Coupled inputs, such as a matrix and a consistent right-hand side.

### Target operations

- Summation, means, dot products, and norms.
- Matrix multiplication and batched matrix multiplication.
- Cholesky, QR, SVD, and selected eigensolvers.
- Linear solves and selected least-squares operations.
- Softmax, log-sum-exp, and normalization.
- Compositions of supported primitives, including attention-like blocks.

### Backend policy

The architecture should permit NumPy/SciPy and PyTorch adapters, with custom callable adapters for other libraries. GPU-specific kernels can be added through a callable wrapper and explicit metadata.

A capability registry records the actual supported combinations. CPU float16 support, bfloat16 support, sparse support, complex support, and high-precision reference support differ by operation and backend.

A declared request can return one of the following outcomes.

| Outcome | Meaning |
| --- | --- |
| Supported | A generator, validator, implementation adapter, and accuracy contract are available |
| Unsupported | A required component or dtype path is unavailable |
| Invalid specification | The request violates a known compatibility rule |
| Construction failed | The attempted method could not produce a valid realized input |
| Feasibility unknown | The system has insufficient evidence to decide feasibility |
| Proven infeasible | A supported verification method established infeasibility |

Construction failure and a search timeout should preserve their own statuses.

## 7. Formal problem statement

Let x denote an input or tuple of inputs. Let D denote the domain described by the user's constraints. Let f_d denote the tested computation under a declared dtype and execution configuration d.

Let r(x) denote a reference result when available, and let E denote an operation-specific error or residual measure.

The basic optimization problem is

$$
\max_{x \in D} E(f_d(x), r(x)).
$$

When no direct reference is used, E may be a residual derived from the operation's mathematical identity. For example, a proposed Cholesky factor L can be assessed by the residual of A - LL^T.

The result is a set of candidate witnesses found under a budget. The budget may constrain wall-clock time, kernel evaluations, device time, reference cost, or total memory.

### Separate discrete and continuous choices

Write the input construction as

$$
x = G_c(\theta),
$$

where c selects a discrete configuration and theta selects continuous or discrete numerical parameters within that configuration.

Examples of c include tensor shape, dtype, layout class, sparse pattern family, spectrum family, and mask configuration.

Examples of theta include rotation angles, positive eigenvalues, log magnitudes, probability parameters, sparse values, and right-hand-side components.

The search engine manages configurations and parameter proposals separately. It validates every realized input used in scoring.

### Multi-objective retention

The tool should retain cases based on several properties.

- Numerical severity under a named metric.
- Mathematical validity and reference confidence.
- Diversity relative to existing cases.
- Reproducibility across repeated runs.
- Small size or low description complexity.

A Pareto archive can preserve useful tradeoffs without combining all properties into one arbitrary score. An optional scalar objective may drive search within a specific campaign.

## 8. Numerical semantics and reference results

This section is part of the product's foundation. Numerical discrepancies require a declared interpretation.

### Three inputs to distinguish

1. The mathematical object requested by the user.
2. The array constructed by the generator in its working precision.
3. The realized array after casting, masking, layout conversion, and transfer into the tested computation.

The realized array defines the input for reference evaluation. Record the changes introduced between the requested object and the realized object separately.

### Four computation quantities

- The exact mathematical operation applied to the realized finite input values.
- A high-precision numerical approximation to that exact operation.
- The tested implementation's output.
- A second implementation's output, when differential testing is used.

An fp64 computation is a useful reference for many lower-precision cases. Its accuracy must be assessed for difficult cases. Agreement between two backends can provide evidence, while shared algorithms or shared libraries can create correlated mistakes.

### Reference hierarchy

| Level | Method | Intended use |
| --- | --- | --- |
| Screening | Higher-precision backend result or inexpensive residual | Score many candidates efficiently |
| Confirmation | Higher-precision recomputation with precision escalation | Investigate retained candidates |
| Independent confirmation | Alternative algorithm, exact small-case arithmetic, or another well-understood reference | Strengthen an important case |
| Certification | Supported interval or exact analysis with an explicit bound | Make a rigorously bounded claim for that case |

Arbitrary precision allows the reference to be recomputed with more digits. An interval bound requires appropriate validated arithmetic throughout the computation. Changing a precision setting alone does not produce a certificate. [mpmath contexts](https://mpmath.org/doc/current/contexts.html)

### Exact lifting of input values

Convert each realized binary floating-point value to an exact rational or exact binary representation before initializing a high-precision reference. Going through a shortened decimal string can change the problem.

A finite Python float can be lifted using its integer ratio. For an arbitrary input dtype, decode its bits or use a verified conversion path. For bfloat16, promotion to float32 preserves finite input values exactly, and the promoted values can then be lifted.

Reference evaluation should increase precision until the relevant error estimate stabilizes to a declared tolerance. Record precision history. If the reference remains unstable or unavailable, retain an unresolved status.

### Execution contract

Record input dtype, output dtype, accumulation dtype when known, rounding assumptions, TF32 settings, reduced-precision reductions, flush-to-zero behavior when relevant, deterministic settings, compiler flags, and backend versions.

PyTorch documents that mathematically equivalent computations can yield different floating-point outputs, and that execution settings can affect precision. A test must therefore preserve its declared configuration. [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)

## 9. Accuracy measures and case classification

A metric describes a discrepancy. A contract determines whether that discrepancy is unacceptable for the intended operation.

Compute the metrics themselves carefully. Norms, residual products, and scale factors can overflow or underflow even when a useful normalized result exists. Use stable scaled computations or stronger arithmetic and record an unresolved-metric status when necessary.

### General output measures

Absolute error is

$$
e_{\mathrm{abs}} = \|\widehat y-y_{\mathrm{ref}}\|.
$$

A relative measure with a declared scale floor is

$$
e_{\mathrm{rel}} =
\frac{\|\widehat y-y_{\mathrm{ref}}\|}
{\max(\|y_{\mathrm{ref}}\|, s_{\min})}.
$$

The floor must have a documented scale and meaning. Report absolute error alongside relative error when the result can be near zero.

Componentwise error, ULP distance, and distributional summaries can be useful. ULP distance requires compatible finite formats and special handling of signed zero, NaN, and infinity. A universal ULP threshold would ignore the operation's conditioning and permitted rounding behavior.

### Linear solve

For a returned solution x_hat to Ax = b, a normwise backward-error indicator is

$$
\eta =
\frac{\|b-A\widehat x\|}
{\|A\|\|\widehat x\|+\|b\|}.
$$

Use compatible norms. Evaluate the residual in stronger arithmetic when practical. Handle a zero denominator explicitly.

Also report forward error when a trustworthy reference solution is available. An ill-conditioned system can have substantial forward error despite small backward error, so both quantities are informative.

### Matrix multiplication

A useful scale-aware residual is

$$
\rho_{\mathrm{mm}} =
\frac{\|\widehat C-C_{\mathrm{ref}}\|}
{\|A\|\|B\|}.
$$

A zero product scale needs a separate defined case. A bound based on the elementwise quantity |A||B| may provide a more informative contract for particular multiplication algorithms.

### Cholesky

For the lower-triangular output L,

$$
\rho_{\mathrm{chol}} =
\frac{\|A-LL^\mathsf{T}\|}{\|A\|}.
$$

Check triangularity, the sign convention for the diagonal, finiteness, and the realized input's positive definiteness. Use the Hermitian transpose for complex inputs.

### QR

Report both reconstruction and orthogonality.

$$
\rho_{\mathrm{QR}} =
\frac{\|A-QR\|}{\|A\|},
\qquad
\omega_Q = \|I-Q^\mathsf{T}Q\|.
$$

Compare invariant quantities. QR sign conventions and singular-vector choices can differ while representing an equally valid answer.

### Probability operations

Check finiteness, nonnegativity where required, normalization along the declared axis, and stable computation of the reference. Differential comparisons should account for masks and the operation's documented behavior for degenerate rows.

### Case categories

| Category | Interpretation |
| --- | --- |
| Confirmed contract violation | The realized input is valid and a sufficiently trusted check fails |
| Accuracy stress case | The input produces substantial error whose contract interpretation requires context |
| Backend disagreement | Implementations disagree and adjudication remains pending |
| Invalid realized input | Casting or construction violated an input requirement |
| Reference unresolved | The reference has insufficient confidence |
| Unsupported configuration | The required backend path is unavailable |
| Nondeterministic case | Repeated runs materially change the outcome |
| Expected exceptional case | The input intentionally exercises a documented NaN, infinity, or boundary behavior |
| Infrastructure failure | A timeout, allocation failure, process failure, or reference failure prevented evaluation |

Only adjudicated cases should enter a bug count.

## 10. Input families and validity-preserving representations

### 10.1 Dense bounded tensors

Support entrywise bounds, sign patterns, selected norm constraints, magnitude distributions, and cancellation patterns.

Simple sampling families should include uniform values, Gaussian values, log-uniform magnitudes, powers of two, values adjacent to representable boundaries, mixtures, and patterns derived from real seeds.

Independent clipping preserves ranges but can alter correlations and norms. The validator measures the final tensor.

### 10.2 Positive-definite matrices with controlled spectrum

Use

$$
A=Q\Lambda Q^\mathsf{T},
$$

with orthogonal Q and positive diagonal Lambda.

In exact arithmetic,

$$
\kappa_2(A)=\frac{\lambda_{\max}}{\lambda_{\min}}.
$$

A fixed-spectrum campaign varies Q while holding Lambda constant. A broader campaign can vary the spectrum within declared ranges.

Generate Q from QR factorization of a random dense matrix with a reproducible sign convention, or compose Givens rotations. Proposal moves can update selected rotation angles.

A small Givens update preserves orthogonality in exact arithmetic and can alter A through a structured similarity transformation. The implementation must manage accumulated numerical drift.

### 10.3 Rectangular matrices with controlled singular values

Use a thin factorization

$$
A=U\Sigma V^\mathsf{T},
$$

where U and V have orthonormal columns and Sigma contains nonnegative singular values.

This supports rectangular shapes, selected rank, prescribed nonzero singular values, and controlled condition number on the nonzero subspace.

Rank-deficient cases need a contract specifying how solutions or singular subspaces are assessed.

### 10.4 Orthogonal and unitary inputs

Use products of Givens rotations or Householder reflectors. Complex inputs use unitary transformations and conjugate transpose.

The construction supplies parameters for search. The validator checks realized orthogonality after casting.

### 10.5 Probability tensors

For a vector of length n with minimum allowed probability alpha, a real-arithmetic construction is

$$
p_i=\alpha+(1-n\alpha)\operatorname{softmax}(z)_i,
\qquad
0\leq\alpha\leq 1/n.
$$

Parameters z can be optimized. This construction gives probabilities above alpha and unit sum in exact arithmetic.

Finite-precision realization requires a normalization tolerance. If alpha equals 1/n, the requested vector is uniform and the parameterization has no meaningful freedom.

Another representation can search directly over simplex-preserving mass transfers.

### 10.6 Sparse inputs

Separate the sparse pattern from numerical values.

Pattern constraints may include a permitted mask, row counts, a bandwidth, symmetry, a graph structure, or a block structure. Value constraints may include ranges, sign, diagonal dominance, or a supported definiteness construction.

A sparse factor B can be used in

$$
A=BB^\mathsf{T}+\alpha I
$$

to create a positive-definite matrix in exact arithmetic for positive alpha. The product can introduce fill-in. The resulting pattern must be measured.

Arbitrary sparsity and arbitrary prescribed spectra are strongly coupled. The tool should expose supported combinations and explicit feasibility outcomes.

### 10.7 Coupled inputs

A generated solve case can include A, b, and a chosen vector x_star.

If b is rounded from A x_star, x_star is the exact answer for the pre-rounding construction. The exact solution of the realized pair A and b can differ. The artifact must distinguish those quantities.

Coupled generation can also enforce properties such as compatible dimensions, shared masks, conservation totals, or matching covariance and mean tensors.

### 10.8 Layout families

Layouts affect implementation behavior while preserving logical values.

Support contiguous arrays, selected transposes, noncontiguous views, batch layouts, and supported alignment offsets. A custom backend may reject particular strides or overlaps.

Keep an exact logical-value record and the realized layout metadata. A kernel whose public contract requires contiguous inputs should be tested under that contract.

## 11. Casting, feasibility, and coupled constraints

A mathematical parameterization is the beginning of validity.

The generation pipeline should perform the following steps.

1. Decode the parameters in a declared working precision.
2. Apply construction-specific consistency operations.
3. Cast into the target storage dtype.
4. Materialize the selected layout and device representation.
5. Measure required constraints on the actual values.
6. Admit valid cases to the target evaluator.
7. Log invalid candidates and why they failed.

For example, rounding can perturb small eigenvalues enough to change positive definiteness. It can also move a probability below its requested floor or introduce additional sparse zeros.

Tolerances should reflect the requested property, dtype, scale, and validation method. Report measured values and tolerances rather than collapsing validity to an undocumented boolean.

A fast screening validator can use inexpensive necessary checks. Retained candidates require the full validator. Large spectral checks may be too expensive for every proposal, which motivates validation caching and a staged design.

When exact verification is unavailable, record that a property was estimated. For instance, an iterative condition estimator should be labeled accordingly.

The system should preserve the originally requested constraints throughout repair. If a proposed repair changes a prescribed spectrum or sparse pattern, it belongs to a separately declared search configuration.

## 12. Candidate generation and search

### 12.1 Seed bank

Begin with a transparent seed bank.

- Ordinary valid random inputs.
- Structured matrices from established generators or faithfully implemented documented constructions.
- Cancellation and scale-separation patterns.
- Representable boundary values and neighborhoods.
- User-supplied real inputs that pass validation.
- Previously confirmed cases compatible with the current task.

Seed types should be recorded so improvements can be traced to their source.

### 12.2 Baseline search

Implement a fixed valid sampler first. It repeatedly samples from the same family and evaluates the same score using the same reference policy.

This provides a useful generator and a baseline for later methods.

### 12.3 Proposed directed search

A first directed method can combine an elite population with parameter-space mutations.

1. Sample several valid seeds.
2. Evaluate them in batches.
3. Keep high-scoring and behaviorally diverse candidates.
4. Propose structure-preserving changes around selected candidates.
5. Validate, evaluate, and retain useful successors.
6. Restart part of the population to explore new regions.
7. Periodically confirm strong candidates with a better reference.
8. Checkpoint the archive and proposal state.

Each input family supplies suitable moves. The common engine handles budgets, candidate states, batched evaluation, archive policies, and logs.

### 12.4 Candidate search methods

| Method | Useful property | Limitation to account for |
| --- | --- | --- |
| Random search | Simple and parallel | Limited use of feedback |
| Differential evolution | Supports black-box objectives | Cost can grow with parameter count |
| Evolution strategies | Can search low-dimensional parameterizations | Requires tuning and noise handling |
| Local structured mutations | Cheap valid neighborhood exploration | Can become trapped in one regime |
| Gradient proposals | Potentially efficient when derivatives help | Rounding and discrete execution create difficult objectives |
| Hybrid surrogate search | Can reduce expensive target evaluations | Surrogate errors can bias exploration |

These are established algorithm families. The contribution would be the proposal rules, representation, scheduling, and demonstrated effectiveness in this setting.

### 12.5 Search around quantization boundaries

A large smooth change in construction parameters can disappear after casting. A tiny change can cross a representable boundary and alter execution.

Track duplicate realized arrays. Use a mixture of coarse parameter moves, smaller local moves, and explicit representable-value exploration where compatible with the family.

An auxiliary smooth score or gradient can propose candidates. The actual target execution and validator decide their realized status.

### 12.6 Adaptive scheduling

A scheduler can allocate work among seed families, configurations, and move scales using their recent improvement rate and cost.

Keep some exploration budget for currently unproductive families. Report the allocation policy, since a scheduler can otherwise conceal unequal effort.

A practical objective is improvement per unit of target-plus-reference cost. Kernel calls, reference calls, and validation time need separate accounting.

### 12.7 Search pseudocode

~~~text
archive = empty_archive()
state = initialize(specification, seed)

while budget.has_capacity():
    configurations = scheduler.choose(state)
    parameters = proposer.generate(configurations, state)
    realized_inputs = family.decode_cast_materialize(parameters)

    valid_inputs, rejected = validator.partition(realized_inputs)
    log.record_rejections(rejected)

    screened = evaluator.screen(valid_inputs)
    state.update(screened)
    archive.add(screened)

    shortlisted = archive.choose_for_confirmation()
    confirmed = evaluator.confirm(shortlisted)
    archive.update(confirmed)

    checkpoint_if_due(state, archive, budget)

return export(archive, state, budget)
~~~

All components must handle empty batches, evaluator exceptions, unsupported configurations, and budget exhaustion.

## 13. Working examples

### 13.1 Cancellation in a float32 sum

Consider the three exactly representable float32 values

$$
[2^{24},\,1,\,-2^{24}].
$$

Their exact sum is 1. In serial left-to-right binary32 arithmetic with rounding to nearest, ties to even, the intermediate addition of 1 to 2^24 rounds back to 2^24. The resulting sum is 0.

A different reduction order can produce 1. This is an educational stress case whose interpretation depends on the declared reduction contract.

The sum's condition indicator

$$
\frac{\sum_i |x_i|}{|\sum_i x_i|}
$$

is very large. A serious report should show that conditioning and the absolute discrepancy. This example can validate the reference machinery without claiming a previously unknown library bug.

### 13.2 Fixed-spectrum solve search

Choose positive eigenvalues geometrically spaced between 1 and 100. Generate A = Q Lambda Q^T while searching Q, and sample right-hand sides under a fixed norm constraint.

For every realized case, verify symmetry, positive definiteness, and the requested condition interval. Evaluate the target solve and compute a stronger-arithmetic residual.

Retain cases with large backward error and confirm selected cases with a high-precision solve. The question is whether search finds unusually revealing entry arrangements within this controlled family.

### 13.3 Normalization with a specified distribution family

Generate logit tensors with a declared magnitude range and structured rows containing mixtures of similar values and widely separated values.

Evaluate a custom normalization kernel against a stable reference. Record normalization error, finiteness, absolute output error, and the mask behavior.

This example uses bounded logits as the input family. A request for normalized probability inputs would use a different family and a corresponding operator.

### 13.4 Rectangular QR

Generate a matrix with controlled singular values and vary its left and right orthogonal factors.

Score reconstruction and orthogonality separately. Avoid elementwise comparison of Q and R against another backend because sign choices can differ.

The result can expose a method that reconstructs A acceptably but loses orthogonality under a particular precision.

### 13.5 A deliberate implementation defect

An intentionally faulty matrix-product adapter can drop the final reduction tile. The tool should find valid inputs that produce a large residual and reduce the case to a small failing shape.

Record it as a seeded test defect. It can validate the search and reduction pipeline, while public claims about real bugs require independently investigated library failures.

## 14. Failure reduction and diversity

### Reduction objective

Given a valid failing case, find a simpler valid case that still satisfies the same named failure predicate.

Simplification can reduce shape, nonzero count, parameter complexity, batch count, or the number of active structural transformations.

Each candidate reduction requires both constraint validation and numerical confirmation. A reduction may increase or decrease numerical error.

### Family-aware reductions

- Dense vectors can remove elements where the contract permits a smaller shape.
- Probability vectors require normalization and floor checks after reduction.
- Positive-definite matrices can use principal submatrices, but condition-number and spectrum constraints need revalidation.
- Fixed-spectrum cases can simplify rotation parameters while keeping matrix dimension fixed.
- Sparse cases can remove supported edges or values only when pattern and rank requirements remain satisfied.
- Coupled solve inputs require a consistent treatment of both A and b.

Offer two reduction modes. One preserves the entire original specification. Another relaxes explicitly selected constraints and labels the resulting case as a different reproduction.

A useful outcome can be a same-size tensor with a simpler construction. Dimension reduction is not always compatible with the original claim.

### Diversity

Do not automatically merge every pair of matrices related by an orthogonal transformation. Such transformations can be the degrees of freedom responsible for different floating-point behavior.

Safe duplicate handling can include exact realized-byte equality and exact replay-configuration equality. Further clustering should use declared features such as error signature, value distribution, conditioning, shape, layout, and reduction outcome.

Rows with different error signatures can remain useful even when their norms and spectra match.

## 15. System architecture

Use a small shared core with explicit interfaces.

| Component | Responsibility |
| --- | --- |
| Specification | Validated request, tolerances, budgets, and supported features |
| Input family | Parameter initialization, decoding, mutations, and reduction proposals |
| Validator | Measurements and validity decisions on realized inputs |
| Target adapter | Invocation of the tested implementation and capability checks |
| Reference adapter | Screening and confirmation computations |
| Metric | Error measures and evidence needed for classification |
| Search engine | Candidate proposals, scheduling, and stopping |
| Archive | Retention, duplicate handling, and case state |
| Artifact writer | Exact arrays, metadata, logs, and replay files |

A candidate state should progress through explicit stages such as proposed, realized, validated, screened, confirmed, replayed, and reduced. Invalid or unresolved cases retain their reasons.

The target adapter should be independent from the input family. A positive-definite family can serve a solve, Cholesky, or eigensolver campaign.

Reference selection belongs to the operation contract. A high-precision scalar reduction and a high-precision eigensolver have very different costs and implementation needs.

Keep the initial execution model single-process where practical. Add worker isolation for native crashes, timeouts, and conflicting backend states as real requirements arise.

## 16. Proposed Python API

This is illustrative API design. The package and functions below are proposed.

~~~python
import tensorcrucible as tc

family = tc.PositiveDefinite(
    shape=(64, 64),
    spectrum=tc.GeometricSpectrum(
        minimum=1.0,
        maximum=100.0,
    ),
    realized_condition_range=(30.0, 120.0),
    symmetry_tolerance=1e-6,
)

task = tc.Task(
    operation=tc.LinearSolve(),
    inputs=tc.Inputs(
        matrix=family,
        rhs=tc.BoundedVector(
            length=64,
            minimum=-1.0,
            maximum=1.0,
        ),
    ),
    target=tc.PyTorchTarget(
        device="cuda",
        input_dtype="float32",
    ),
    metric=tc.NormwiseBackwardError(),
    reference=tc.ReferencePolicy(
        screening="float64",
        confirmation="adaptive_precision",
    ),
)

result = tc.search(
    task,
    method="structured_population",
    budget=tc.Budget(wall_seconds=600),
    seed=11,
)

result.summary()
result.export("cases/solve_campaign")
~~~

The example values demonstrate configuration structure. Release defaults and tolerances require validation on supported dtypes and tasks.

### Custom target

~~~python
def custom_solve(matrix, rhs):
    return my_library.solve(matrix, rhs)


target = tc.CallableTarget(
    function=custom_solve,
    operation="linear_solve",
    device="cpu",
    input_dtype="float64",
    implementation_id="my_library.solve",
)
~~~

The adapter must specify how it reports statuses, how inputs are copied or mutated, how device synchronization occurs, and what output structures it returns.

### Generation without search

~~~python
inputs = tc.generate(
    family,
    count=32,
    dtype="float32",
    seed=11,
)

inputs.validate()
inputs.export("generated_inputs")
~~~

This mode is useful for library tests and for separating generator overhead from search performance.

## 17. Proposed command-line workflow

Use one specification file as the reproducible source of the request.

~~~yaml
schema_version: 1
operation: linear_solve

inputs:
  matrix:
    family: positive_definite
    shape: [64, 64]
    spectrum:
      type: geometric
      minimum: 1.0
      maximum: 100.0
    realized_constraints:
      positive_definite: true
      condition_2:
        minimum: 30.0
        maximum: 120.0
  rhs:
    family: bounded_vector
    length: 64
    minimum: -1.0
    maximum: 1.0

execution:
  backend: pytorch
  device: cuda
  input_dtype: float32
  deterministic_policy: record_and_repeat

accuracy:
  metric: normwise_backward_error
  screening_reference: float64
  confirmation:
    method: adaptive_precision
    initial_decimal_digits: 80
    maximum_decimal_digits: 320

search:
  method: structured_population
  seed: 11
  budget:
    wall_seconds: 600
  archive:
    maximum_cases: 20

output:
  directory: cases/solve_campaign
~~~

The decimal precision settings are proposed starting values. The reference policy must also define its stability criterion.

~~~bash
tensorcrucible check campaign.yaml
tensorcrucible generate campaign.yaml --count 32
tensorcrucible search campaign.yaml
tensorcrucible inspect cases/solve_campaign/case-0001
tensorcrucible replay cases/solve_campaign/case-0001
tensorcrucible reduce cases/solve_campaign/case-0001
tensorcrucible compare benchmark_suite.yaml
~~~

The check command reports compatibility, constraints, the selected reference policy, and estimated resource requirements. It should make any unavailable target dtype or backend path visible before a long campaign.

## 18. Case artifacts and reproducibility

A case should contain enough information to reconstruct the exact tested computation.

~~~text
case-0001/
    inputs.npz
    outputs.npz
    specification.yaml
    evidence.json
    environment.json
    replay.py
    README.md
~~~

Use a storage format that preserves the actual dtype representation. For bfloat16 or other formats unsupported by the chosen array container, store raw bits with explicit dtype, shape, byte order, and decoding instructions.

### Evidence fields

- Case schema version and unique identifier.
- Cryptographic hashes of input bytes and configuration.
- Target implementation identity and version.
- Actual input and output dtypes.
- Array shapes, strides, layouts, and masks.
- Measured mathematical constraints and validation tolerances.
- Screening and confirmation metrics.
- Reference precision, method, and stability history.
- Case classification and failure predicate.
- Search method, seed, evaluation counts, and elapsed time.
- Replay outcomes and nondeterminism statistics.
- Reduction history and any explicitly changed constraints.

The environment record should include device model, driver, runtime, BLAS or solver library where known, package versions, compiler flags, and relevant numerical settings.

A random seed helps reproduce the generation procedure. Saved input arrays provide the authoritative reproduction of the observed case.

### Interrupted runs

Write artifacts into a temporary case directory, finish writing and hashing the payloads, then atomically publish the completed case manifest.

Checkpoint search state and RNG state on a configurable interval. On resume, verify compatibility with the current task and environment. Archive writes need stable IDs to prevent duplicate or partially overwritten cases.

### User-readable case report

The report should answer five questions.

1. What operation and implementation were tested?
2. What mathematical properties did the realized input have?
3. Which measured behavior triggered retention?
4. How was that behavior confirmed?
5. How can another developer replay it?

## 19. Performance engineering

### Batch where operations support it

Generate and validate batches on a common backend. Keep arrays on the device across target evaluations when possible.

Measure costs independently. Matrix generation, condition validation, the target operation, and reference confirmation can each dominate a different campaign.

### Avoid repeated cubic work

Constructing a dense spectral matrix and computing its eigenvalues can both cost cubic time. Cheap parameter updates can help, but post-cast validation still needs an explicit strategy.

For fixed-spectrum real-arithmetic updates, cache construction state. Use periodic full checks, stronger checks for retained cases, and measured invalid rates. An estimated validation path should be labeled.

### Keep search state compact

Search over structured parameters where possible. A small set of rotation angles or factor parameters can reduce search dimensionality, but too restrictive a representation can also hide difficult regions.

Expose the representation so users can understand which part of the valid domain is reachable.

### Use staged references

Most candidates can be screened cheaply. Confirm a smaller set at higher precision or with independent residual calculations.

The benchmark must include all confirmation cost used to report retained failures.

### Account for asynchronous devices

GPU timing requires synchronization or appropriate device events. Record warm-up, compilation, caching, batching, and transfer policy.

End-to-end time and device-only time answer different questions and should be reported separately.

### Bound memory and execution

Estimate candidate memory before batching. Adapt batch sizes to available resources.

A worker failure should be reported as an execution result. Recovery can retry a reduced batch or isolate a candidate, preserving the original task and budget accounting.

## 20. Correctness testing

The tool itself needs tests that target numerical and structural mistakes.

### Generator properties

- Measured spectra and condition numbers agree with requested tolerances.
- Positive-definite inputs remain valid after the declared dtype conversion.
- Probability tensors satisfy their axis-specific constraints.
- Sparse patterns and realized nonzero counts are recorded accurately.
- Orthogonal factors meet measured orthogonality tolerances.
- Coupled inputs preserve their declared relationships within the specified realization policy.
- Incompatible requests produce accurate statuses.

### Reference properties

- Exact small reductions agree with rational arithmetic.
- Precision escalation behaves correctly on cancellation examples.
- The reference uses the realized values rather than unrounded construction parameters.
- Complex and masked operations follow their declared conventions.
- Zero denominators, subnormals, NaN, infinity, and signed zero have explicit handling.

### Search properties

- Every scored candidate has a recorded validity state.
- Evaluation and time budgets are enforced.
- Duplicate realized inputs are detected under identical execution settings.
- A poor proposal cannot corrupt a previously retained case.
- Resume reconstructs RNG and archive state consistently.
- Native failures and unsupported operations remain separate from numerical violations.

### Reduction properties

- The reduced case passes the applicable input validator.
- Its named failure predicate survives confirmation.
- Constraint changes are recorded.
- The final replay script loads exactly the exported arrays.

### Seeded defects

Include deliberately faulty implementations to verify the end-to-end system. Label them in benchmark data and reports.

Examples include a dropped reduction tile, an incorrect normalization axis, a missing mask, or an unjustified low-precision accumulation path.

## 21. Benchmark design and meaningful improvements

The desired result is a useful tool. Benchmarks establish whether its proposed search improvement is real.

### Benchmark matrix

Cross several operation families, input families, dtypes, shapes, and implementations.

| Operation | Relevant constraints | Primary measures |
| --- | --- | --- |
| Sum and dot product | Range, norm, cancellation structure | Absolute error and scale-aware error |
| Matrix multiplication | Dimensions, singular values, scale | Normalized product residual |
| Cholesky | Symmetry, positive definiteness, condition range | Reconstruction residual and status |
| Linear solve | Matrix family and right-hand side constraints | Backward and forward error |
| QR | Rank and singular values | Reconstruction and orthogonality |
| Softmax | Logit range, axis, mask | Reference error and normalization |
| Selected composite | Declared primitive contracts | Task-specific validated measures |

The table is a target coverage plan. A release should state the combinations it actually supports.

### Baselines

1. Uniform valid random sampling from the same family.
2. Structured sampling using established matrix-generation techniques.
3. Error-guided perturbation with a documented validity check and repair or rejection policy.
4. A compatible published method, where its implementation and execution requirements permit a fair comparison.
5. The proposed engine with important components removed.

If an existing tool cannot run a target under comparable conditions, report that compatibility result and use a separate common subset for direct comparison.

### Fairness controls

Use the same input constraints, target operation, failure criterion, confirmation policy, hardware, and resource budget.

Report end-to-end wall time, target evaluations, invalid proposals, confirmation cost, and memory.

Repeat searches with independent seeds. Show distributions and uncertainty, especially for time-to-failure and rare discoveries.

Hold out some kernels, shapes, and families from search tuning. A method tuned to one decomposition can appear general until tested elsewhere.

### Primary outcomes

- Time to the first confirmed contract violation.
- Probability of finding a confirmed case within a fixed budget.
- Number of distinct, investigated failures.
- Severity distribution of confirmed stress cases.
- Valid-candidate yield.
- Fraction of retained cases that reproduce.
- Size and simplicity of reduced cases.
- Cost of generation, validation, target execution, and confirmation.

### Proposed significance targets

A noticeable improvement might be a several-fold reduction in discovery time across multiple families, useful confirmed cases repeatedly missed by strong baselines, or a major improvement in valid-candidate yield on expensive constrained domains.

These are proposed acceptance goals. No speedup or discovery count has been measured for this design.

Prefer a clear advantage on a coherent set of problems over an average that hides regressions. Report negative results and domains where simpler sampling wins.

### Fault interpretation

A model's input sensitivity, a documented numerical limitation, and an implementation defect can all generate interesting results. Only appropriate adjudication should turn a case into a claim of a software bug.

When reporting a new issue to a maintainer, supply the exact contract, artifact, reference evidence, and a compact reproduction.

## 22. Implementation stack and repository organization

### Initial stack

| Component | Proposed choice | Reason |
| --- | --- | --- |
| Language | Python 3.11 or later | Scientific ecosystem and accessible integration |
| CPU arrays and numerics | NumPy and SciPy | Baselines, factorizations, residuals, and initial generators |
| GPU and tensor adapters | PyTorch | Batched operations and practical device support |
| Strong small-case references | mpmath and exact rational arithmetic where suitable | Precision escalation and transparent checks |
| Specification validation | Dataclasses initially, a schema library if needed | Explicit contracts without excessive dependencies |
| CLI | argparse or Typer | Reproducible commands |
| Tests | pytest | Property-oriented and regression tests |
| Artifacts | JSON, YAML, array payloads, and raw bits when required | Portable inspection and exact input storage |

Native extensions, custom CUDA kernels, and distributed execution can follow demonstrated bottlenecks.

### Proposed repository

~~~text
tensorcrucible/
    pyproject.toml
    README.md
    src/tensorcrucible/
        status.py
        precision.py
        specification.py
        capabilities.py
        families/
            dense.py
            spectral.py
            probability.py
            sparse.py
        validation/
            constraints.py
            realization.py
        targets/
            numpy_target.py
            torch_target.py
            callable_target.py
        references/
            screening.py
            precision.py
            exact_small.py
        metrics/
            residuals.py
            contracts.py
        search/
            random_search.py
            population.py
            proposals.py
            scheduler.py
        reduction/
            family_reducers.py
        artifacts/
            schema.py
            export.py
            replay.py
        cli.py
    tests/
        generators/
        references/
        contracts/
        search/
        replay/
    benchmarks/
        specifications/
        seeded_defects/
        runners/
    examples/
    docs/
~~~

This is a proposed mature layout. Create modules as their responsibilities emerge. Early implementation can use fewer files while preserving these boundaries.

## 23. Development roadmap and decision gates

The phases below are planning estimates for someone already comfortable with Python and linear algebra. They are not delivery guarantees. Course load, numerical debugging, backend access, and baseline installation can change the pace.

### Phase A: A trustworthy vertical path, roughly one to two weeks

Build specification parsing, one structured family, one operation, a reference or residual, valid random sampling, exact artifact export, and replay.

A fixed-spectrum solve or Cholesky workflow is a reasonable technical anchor. A reduction workflow is a simpler reference check.

Acceptance requires realized-input validation and a report that can distinguish an invalid input, an unresolved reference, and a retained numerical case.

### Phase B: The shared search engine, roughly two to four additional weeks

Add several proposal moves, batching, archive diversity, checkpointing, and cost accounting. Compare with the valid random baseline.

The first decision gate concerns whether feedback and structure preservation improve discovery enough to justify further algorithm work. If gains are weak, inspect representation coverage, objective quality, casting duplicates, and validator cost before adding many adapters.

### Phase C: Breadth through reusable components, roughly four to eight additional weeks

Add rectangular spectral inputs, probability tensors, selected sparse families, matrix products, QR, and normalization operations.

The test is architectural reuse. A family should serve multiple operations and an operation should accept multiple compatible families.

### Phase D: Reduction and strong confirmation

Add family-aware reduction, adaptive-precision confirmation, independent checks for important cases, and cross-machine replay where feasible.

Acceptance includes compact reproducible examples and clear reference confidence.

### Phase E: A substantial public release

Publish the capability matrix, benchmark runner, confirmed case corpus, documented API, CLI, installation instructions, and limitations. Include reproducible comparison results with identified baselines.

The broad product vision remains constant across these phases. Each phase makes another part of the shared system complete.

## 24. Risks, limitations, and unresolved questions

### Existing work may cover more than its abstract reveals

The combined novelty needs a deeper implementation-level review. Inspect Predoo, FuMi, FPGen, CIGEN, S3FP, NNSmith, later tensor-fuzzing work, and structured numerical testing libraries.

The 2026-12-01 gap check in Section 5 covered READMEs and abstracts only. Priorities for code-level review: Predoo's guidance mechanism, gpuemu's generators and minimizer, and the tolerance calibration paper arXiv 2607.16228.

The current literature comparison establishes a promising direction and significant overlap.

### A parameterization can hide the useful cases

A search over a small set of rotations can be efficient but restrictive. Maintain several construction families and document their reachable sets.

### Validation can dominate the computation

Spectral checks can cost more than a target kernel. The project may require family-specific validation schedules and better incremental methods.

### A strong-looking error can have a weak interpretation

Near-zero references inflate relative error. Large condition numbers can explain forward error. Reference errors can dominate. Operation-specific contracts and confirmation are essential.

### Dtype conversion can undermine construction guarantees

Always measure the actual tested values. Record how much requested properties changed.

### Search can overfit seeded defects

Include genuine numerical stress cases, correct controls, and independently investigated real implementations. Hold out targets during search tuning.

### Reproducibility has several levels

Exact array replay is attainable. Exact outputs across GPUs, library versions, and reduction implementations may depend on the declared execution environment.

### The broad scope needs a strong common core

If every operation requires a completely separate search engine, the architecture is not yet delivering the intended breadth. Reusable representations, validator contracts, and proposal interfaces are central.

### Useful outcomes can include expected limitations

A tool can help a user choose a precision or algorithm even when no implementation defect exists. Reports should preserve that distinction through case categories.

## 25. Mathematical and engineering prerequisites

### Essential foundations

- Floating-point representation, unit roundoff, cancellation, overflow, and underflow.
- Vector and matrix norms.
- Conditioning and numerical stability.
- Eigenvalues, singular values, QR, Cholesky, and linear solves.
- Basic constrained optimization and randomized search.
- Python testing, packaging, process management, and reproducible file formats.

For binary round-to-nearest formats, commonly used unit roundoffs are 2^-11 for binary16, 2^-8 for bfloat16, 2^-24 for binary32, and 2^-53 for binary64. Machine epsilon is often defined as the distance from 1 to the next larger representable value and is twice these values.

### Learn while building

- Givens rotations and Householder transformations.
- Backward-error analysis.
- Numerical residual evaluation.
- GPU timing and precision settings.
- Population search and fair optimizer comparisons.
- Precision escalation and validated arithmetic.

### Later specialization

- Manifold optimization.
- Sparse spectral constructions.
- Compiler instrumentation or symbolic execution.
- Interval verification of small bounded domains.
- Efficient native proposal and validation kernels.

A new learned generative model is optional. The core problem can be approached through explicit representations, numerical algorithms, and feedback-guided optimization.

## 26. Definition of a substantial release

A substantial release should let an external developer do useful work without rewriting the engine.

### Functional deliverables

- Several supported mathematical input families.
- Several supported numerical operation families.
- CPU support and at least one usable GPU pathway.
- Custom callable targets.
- A shared search engine with family-aware proposals.
- Measured constraints on realized values.
- Screening and stronger reference confirmation.
- Case classification and family-aware reduction.
- Reproducible artifacts and standalone replay.
- A capability table describing supported combinations.

### Scientific and technical evidence

- Strong baselines on a common supported domain.
- Repeated runs with fair budgets.
- Independent checks of important retained cases.
- Reported domains where the proposed search helps and where it does not.
- A public regression corpus with labeled seeded defects and adjudicated real cases.
- Precisely scoped statements about validity and coverage.

### Claims the release could earn

The release might demonstrate faster discovery of difficult valid inputs, broader constraint combinations under one API, stronger replay and reduction workflows, or improved diagnosis of numerical failures.

Measured results determine the claims. Packaging and breadth support adoption once the engine establishes value.

## 27. First implementation session

The first session should leave a tiny complete program that can be trusted.

1. Create a Python environment with NumPy, SciPy, mpmath, and pytest.
2. Implement exact reference checks for a small cancellation example.
3. Generate a positive-definite matrix from a known spectrum and an orthogonal factor.
4. Cast it to the intended target dtype.
5. Measure symmetry, eigenvalue signs, and realized condition number.
6. Run a solve and compute a stronger-arithmetic residual.
7. Save the realized arrays and execution settings.
8. Replay the saved case through a separate entry point.

A minimal scaffold for the spectral construction is shown below. This is an educational snippet rather than the proposed package API.

~~~python
import numpy as np

rng = np.random.default_rng(11)
size = 16

basis, upper = np.linalg.qr(rng.standard_normal((size, size)))
signs = np.where(np.diag(upper) < 0.0, -1.0, 1.0)
basis = basis * signs

eigenvalues = np.geomspace(1.0, 100.0, size)
constructed = (basis * eigenvalues) @ basis.T

# Use one rounded triangle to define a symmetric realized float32 matrix.
rounded = constructed.astype(np.float32)
upper_triangle = np.triu(rounded)
matrix = upper_triangle + np.triu(rounded, 1).T

realized = matrix.astype(np.float64)
measured_eigenvalues = np.linalg.eigvalsh(realized)
condition_2 = measured_eigenvalues[-1] / measured_eigenvalues[0]

print("Positive definite:", bool(measured_eigenvalues[0] > 0.0))
print("Realized condition number:", condition_2)
~~~

The measured eigenvalues above are fp64 numerical estimates. A formal positivity certificate would require a stronger validated method. Copying a rounded triangle preserves symmetry and can perturb the originally requested spectrum, which is why measurement remains necessary.

After this path works, add a random-search loop and a structured proposal loop using the same evaluator. That provides the first direct test of the central algorithmic hypothesis.

## 28. Glossary

| Term | Meaning in this project |
| --- | --- |
| Input family | A supported mathematical class of inputs and its construction parameters |
| Realized input | The actual values and layout supplied to the tested implementation |
| Constraint-preserving move | A proposal designed to retain specified mathematical properties |
| Condition number | A measure of the problem's sensitivity to input perturbations |
| Forward error | Difference between a computed output and a trusted reference output |
| Backward error | Size of an input perturbation that could explain the computed result |
| Residual | Discrepancy in the mathematical identity the computed result should satisfy |
| Reference | A computation used to assess the target, with a declared confidence level |
| Oracle | The overall mechanism deciding whether a case violates a contract |
| Contract | Declared requirements for input validity and output behavior |
| Witness | A concrete input and execution that demonstrate an observed behavior |
| Reduction | Simplification of a case while preserving specified properties and its failure |
| Differential testing | Comparing implementations and investigating disagreements |
| Manifold | A constrained geometric space that can supply valid search coordinates |
| Screening | Inexpensive first evaluation of many candidates |
| Confirmation | Stronger evaluation of a retained candidate |
| Coverage | A precisely defined record of explored configurations or behaviors |
| Certification | A supported mathematical verification with an explicit bound |

## 29. Sources and further reading

Sources below support the prior-work comparison and implementation guidance. The algorithm architecture, proposed interfaces, development estimates, and acceptance goals are original design recommendations in this document.

The Jacobik comparison is based on the README supplied by the user. Its source code and claimed performance were not independently inspected here.

1. **Guo and Rubio-González, Efficient Generation of Error-Inducing Floating-Point Inputs via Symbolic Execution, ICSE 2020.** Introduces FPGen and evaluates error-inducing inputs for numerical programs. [Paper](https://web.cs.ucdavis.edu/~rubio/includes/icse20.pdf)

2. **Miao and colleagues, Input Range Generation for Compiler-Induced Numerical Inconsistencies, ICS 2024.** Describes CIGEN and input-region search for compiler-induced differences. [Paper](https://web.cs.ucdavis.edu/~rubio/includes/ics24.pdf)

3. **S3FP.** Guided random testing for floating-point error estimation. [Repository](https://github.com/soarlab/S3FP)

4. **Predoo.** Precision-error-guided testing of deep-learning operators. [Repository](https://github.com/predoodl/predoo)

5. **Zhang, Papadakis, and Zhou, FuMi, ACM Transactions on Software Engineering and Methodology.** Runtime precision measurement and tensor perturbation framework. [Publication](https://doi.org/10.1145/3734866)

6. **Liu and colleagues, NNSmith, ASPLOS 2023.** Valid tensor-program generation and numerical input search for deep-learning compiler testing. [Repository](https://github.com/ise-uiuc/nnsmith) · [Paper](https://naizhengtan.github.io/doc/papers/nnsmith23liu.pdf)

7. **LAPACK DLATMS.** Structured matrix generation with specified singular values or eigenvalues and structural controls. [Source and documentation](https://www.netlib.org/lapack/explore-html/da/d00/dlatms_8f_source.html)

8. **PyTorch numerical accuracy documentation.** Explains numerical behavior and precision considerations across operations and execution settings. Consult the documentation matching the installed release. [Documentation](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)

9. **mpmath documentation.** Arbitrary-precision contexts and precision management. The availability and rigor of any interval computation must be checked for the specific operation. [Contexts](https://mpmath.org/doc/current/contexts.html) · [Basic usage](https://mpmath.org/doc/current/basics.html)

10. **Herbie.** A neighboring tool for improving floating-point expressions, useful for understanding the broader numerical reliability ecosystem. [Project](https://fpbench.cs.washington.edu/)

11. **gpuemu.** An existing operator-aware GPU-kernel validation project with structured test distributions and replay artifacts. Its advertised capabilities are relevant overlap, and its methods and performance require direct verification before comparison. [Repository](https://github.com/Skelf-Research/gpuemu)

12. **Sarkar, Test-Input Generation for Tensor Programs: What Actually Finds Kernel Bugs, arXiv 2606.27396, 2026.** Compares fixed input strategies for kernel testing on gpuemu. [Paper](https://arxiv.org/html/2606.27396)

13. **ACETest, ISSTA 2023.** Automated constraint extraction for testing DL operators. [Paper](https://arxiv.org/pdf/2305.17914)

14. **ConFL.** Constraint-guided fuzzing for ML frameworks. [Paper](https://arxiv.org/pdf/2307.05642v1)

15. **DELA.** Detecting errors induced by large atomic condition numbers. [Paper](https://arxiv.org/pdf/2412.20804)

16. **Computing Floating-Point Errors by Injecting Perturbations (PI-detector).** [Paper](https://arxiv.org/html/2507.08467)

17. **Unread leads.** gpuemu companion paper [arXiv 2606.20128](https://arxiv.org/abs/2606.20128) and tolerance calibration paper [arXiv 2607.16228](https://arxiv.org/abs/2607.16228).

## 30. Implementation decisions and status

### Environment

- Development on Python 3.14 in `.venv`. Package declares Python 3.11 or later.
- Dependencies: numpy, scipy, mpmath, pyyaml, threadpoolctl. Dev: pytest, hypothesis, ruff.
- PyTorch deferred. The RTX 5070 Ti requires CUDA 12.8 or later builds.
- NumPy uses OpenBLAS 0.3.34 with 24 threads by default. Thread count must be recorded and fixed for replay.

### Decisions

| Topic | Decision |
| --- | --- |
| Status values | snake_case `StrEnum` values. Part of the artifact schema |
| Stage order | proposed, realized, validated, screened, confirmed, replayed, reduced. No skipping. Rejection allowed from proposed through screened and requires a reason. After confirmation, issues go to `CaseCategory` |
| Exact lifting | Only Python float and NumPy float16, float32, float64. Other types raise `TypeError`. Non-finite raises `NonFiniteValue`. Signed zero lifts to 0 |
| mpmath lifting | Exact regardless of the current context precision |
| bfloat16 | Stored as uint16 bits. Encoding accepts float32 only to avoid double rounding. Round to nearest even. NaN stays NaN with its sign |
| Digest | SHA-256 over dtype name, shape, and little-endian C-order values. Layout recorded separately. Numeric dtypes only |
| Backward error norm | Infinity norm by default, recorded per case |
| Confirmation residual | For float16, bfloat16, float32 targets, products are exact in float64 and `math.fsum` is correctly rounded, giving a near-certified backward error. float64 targets need rational or mpmath arithmetic |
| Forward error reference | mpmath at 80, 160, 320 digits. Stable when successive results differ by less than 2^-60 relative. Otherwise `reference_unresolved` |
| Symmetric construction | Symmetrize in float64 before casting. Casting preserves exact symmetry |
| Right-hand side | Independent bounded vector in Phase A. Coupled x_star construction later |
| Randomness | PCG64 explicitly, `SeedSequence(seed, spawn_key=(candidate, input slot))`. Order independent |
| Rounding to target | float64 to float16, float32 by NumPy cast (tested as a single correct rounding). float64 to bfloat16 via round-to-odd float32, avoiding double rounding |
| Haar orthogonal factor | QR of a Gaussian matrix with columns signed so diag(R) is positive |
| Bounded vectors | Sample uniformly between the tightest representable bounds inside [min, max], so realized values never leave the requested range |
| Validation results | Each check is a `Measurement` with value, bounds, method, and evidence (verified or estimated). `passed` is true, false, or undetermined. A candidate is admitted only if every check passed |
| Positive definiteness | Default: float64 `eigvalsh` with heuristic margin 8 n u ‖A‖_F, estimated. `exact=True`: Sylvester criterion by Bareiss integer elimination on the integer-scaled realized matrix, verified. About 0.15 to 0.4 s at n = 64, 5 to 12 s at n = 128; larger sizes need a verified floating-point method |
| Realized condition number | Interval from the eigenvalue margin, clamped at 1, compared with the requested range. Always estimated |
| Realized arrays | Read-only, C-contiguous. Saved realized arrays, not seeds, are authoritative, since QR and matmul bits can vary with BLAS build and threads |
| Contract threshold | eta > c n u with c declared in the specification. No validated default |
| Specification parsing | Structural checks only. Unknown keys, duplicate keys, bools as numbers, and exponent strings like `1e-6` are rejected with a dotted path. Null means default |
| Invalid vs unsupported | Known but unimplemented choices (pytorch, cuda, bfloat16, structured_population) parse; the capability registry reports them unsupported. Requested condition outside the realized range is a feasibility question for `check`, not a parse error |
| Specification extras | `execution.implementation` (dotted import path), `execution.threads`, `accuracy.threshold_factor`, `accuracy.confirmation.stability_tolerance`. Decimal digits at least 17 |

### Phase A steps

| Step | Content | State |
| --- | --- | --- |
| 0 | Repository setup | Done |
| 1 | `status.py`, `precision.py` | Done, 126 tests |
| 2 | Exact reference for the cancellation example: `references/exact_small.py`, `references/ordered.py` | Done, 142 tests total |
| 3 | Specification dataclasses and YAML loading: `specification.py`, `examples/solve_spd_float32.yaml` | Done, 254 tests total |
| 4 | Positive-definite and bounded vector families: `families/`, `rng.py`, rounding additions in `precision.py` | Done, 325 tests total |
| 5 | Realized-input validation with estimated and verified labels: `validation/` | Done, 361 tests total |
| 6 | NumPy and SciPy solve targets, metrics, references, capability registry | Next |
| 7 | Random search, budget, cost accounting, archive | Planned |
| 8 | Case artifacts and replay | Planned |
| 9 | CLI: check, generate, search, inspect, replay | Planned |
| 10 | Acceptance tests | Planned |

Step 10 forces each outcome: an invalid input from a float16 cast of spectrum [1e-9, 1], an unresolved reference from a near-singular matrix with capped precision, and a retained case from a seeded float16-downcast solver. An explicit-inverse solver serves as a control whose backward error grows with condition number.

### Open items

- License.
- Code-level prior-work review (Section 24).
- CI with a Python 3.11 through 3.14 matrix and a derandomized hypothesis profile.

