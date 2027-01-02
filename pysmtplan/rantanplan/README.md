# RanTanPlan, copied

The C++ engine of pysmtplan. It is [RanTanPlan](https://github.com/pyPMT/rantanplan), written by
Joan Espasa Arxer and contributors, with the PDDL+ support and the `encoding` interface of
[the fork](https://github.com/MFaisalZaki/RanTanPlan) at commit
`43b41b5031f3cc2698b36c1cad973b02fa359309`.

It is here only until RanTanPlan itself has those changes. Then this directory goes, `rantanplan`
becomes a dependency, and `pysmtplan/cpp.py` imports `rantanplan.encoding` again.

Fix things in the fork first and copy them here, so that the two do not drift apart. This is its
`rantanplan/` directory but for:

* `cli.py` and `__main__.py`, left out;
* `__init__.py`, which only checks the version of z3 and registers no engine with unified-planning;
* `cpp/CMakeLists.txt`: where the module is installed, the path from there to z3's library, and a
  nanobind domain of its own, so that an installed `rantanplan` can be imported beside it.
