# Contributing to Golfo Lab

Start with the [CPU checks](README.md#setup). A new mechanism should have a small
test that works offline. Include the exact command, any new dependency, and the
scientific question behind a change.

For a new experiment, first check prior work and existing implementations. Link the
relevant source, explain the difference, and name the simplest matching control.
Keep the training prefix fixed across arms. Choose the decision rule before scoring
a new validation panel. Once its outcomes have guided a design choice, use a fresh
panel to confirm that choice.

For a change to the adaptive filter, compare the implementation against a small
independent reference and check normalization, causal prefixes and overlap. Run
Lean and identify any assumptions that the proof leaves to numerical tests.

Keep raw samples, weights, credentials, personal paths and output folders out of
commits. Share aggregate statistics and reproducible commands. Pull requests
should describe the result, limitations and tests in a few sentences.
