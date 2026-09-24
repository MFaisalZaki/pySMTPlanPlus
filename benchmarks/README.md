# Benchmarks

These PDDL+ domains and problems are copied verbatim from the `benchmarks/` directory of
[KCL-Planning/SMTPlan](https://github.com/KCL-Planning/SMTPlan):

* `car_nodrag`: the car domain of Bogomolov et al. without drag (a process, an event, instantaneous actions).
* `generator_linear`: the generator with linear refuelling (durative actions, linear continuous change).
* `generator_nonlinear`: the generator with quadratic refuelling.
* `generator_events`: the generator with refuelling as a process and tank-empty / overflow events.
* `generator_toricelli`: the generator with Torricelli's law refuelling.

A few files use syntax the unified-planning reader rejects (CRLF line endings, `? g`,
single-bound duration constraints, actions declared after processes). `pysmtplan` normalises
them on the fly, see the top-level README.
