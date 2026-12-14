# A control for stale intermediate values

Run with Python 3.12 (tested on 3.12.16). Both scripts use only the standard library, need no network or training data, and write JSON to standard output. From this folder run

    python trace_audit.py > reproduced.json
    python paired.py > paired_reproduced.json

Compare parsed results with audit.json and paired.json. See pages headed "A controlled counterexample" and "What happened in 1,000 paired graphs" in the accompanying study. All examples are synthetic. The scripts do not train or time a neural network.

Each graph has a directed ring plus three distinct non-self destinations per node. Each edge has an integer weight in [1,12]. Node 0 is the source. Before and after each edit, synchronous Bellman-Ford distances at round R must match Dijkstra. Unconverged cases are counted and excluded. Round 0 and the final round cannot be clamped. We insert old scalar distances for chosen node-round pairs into an otherwise fresh execution and continue normally.

## Reading audit.json

For each n in {24,48}, draw 500 base graphs. Use a uniformly selected directed edge or select among edges satisfying d[u]+w=d[v] and increase its cost. The second regime shares the first regime's base graphs. Uniform decreases require w>1, so comparisons across edit directions in this run are exploratory. changed_answers counts edits changing at least one final distance. same_answer_changed_trace records changes at intermediate rounds with unchanged distance vector. individually_harmful counts changed slots whose isolated substitution makes the final distance vector wrong. joint_failures counts edits where simultaneously substituting every individually harmless changed slot breaks the vector. any_single_round_joint_failure tests groups confined to one round. This is an intentionally aggressive stress test, not a fixed-budget deployment policy.

## Reading paired.json

Separate graphs use seeds n*100000+5000+j. Select a common edge of weight at least two, then apply either -1 or +1 independently. Reuse those graphs at each horizon. The same base instance contributes one pair to each horizon. Do not pool horizons as independent observations. Both directions have to converge to be included. Cases with no harmful joint effect are included in the denominator even when there are no changed slots. The code contains an analytic four-node sanity check.

## Search records

searches.txt lists 67 discovery searches, plus identifiers for the citation queries. forward-links.txt is a snapshot of 12 raw OpenAlex citing lists for offline screening, with some duplicate entries across lists. Dates are metadata, not publication verification. The attached study and matrix contain the selected sources. OpenAlex API information is at https://developers.openalex.org/ .

## Optional sequence control

Generate the four splits with the following commands. The output is JSON Lines, one edited pair per line. Indices in a program are zero-based. Each instruction is [operator, destination, first operand, second operand]. Both operands use pre-instruction values. The edited pair members differ by one starting bit or one operator.

    python programs.py train 6000 > train.jsonl
    python programs.py validate 750 > validate.jsonl
    python programs.py test 1000 > test.jsonl
    python programs.py long 1000 > long.jsonl

The expected counts of changed answer vectors are 2542, 342, 396 and 285, respectively. Never feed the labels field into the model. Hide withheld_until_commit until after retaining the revised cache. The generator supplies exact targets and one follow-up operation per example. It is not a trained sequence model.
