# Parser backend snapshot

This source-only snapshot supplies the native SWAP, SR-GAP, ML-GAP and set-based
transition systems and Stanza scoring adapters used by the main pipeline.
Compound-SWAP and dependency constraints are supplied by the main package.

Core transition and neural-model files retain their recorded source. The small
prepare/protocol adapters expose the functions used by this project and omit
unrelated corpus registries and command-line training entry points. Stanza is
installed separately; its license notice is retained under licenses/ in the
main repository. Algorithm references remain in the source docstrings.

SNAPSHOT.json pins the included source files by content. The loader verifies
these fingerprints before importing the backend. No data, models or Git history
are included.
