# MCIT

Source code for the Motor–Cognitive Integrated Task (MCIT).

- [Real-time runtime](real_time/README.md) covers the Windows demo, camera and pose-inference workflow, optional Polar H10 connection, and packaging.
- [Post-processing](post_processing/README.md) computes trial metrics and summaries from event timestamps supplied by the operator.

The runtime requires an approved ONNX pose model supplied separately. Post-processing requires an input file with authorized trial event timestamps.
