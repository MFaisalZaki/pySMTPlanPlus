#pragma once

#include "pass.hpp"

namespace rantanplan {

/**
 * @brief Takes what the planner does not choose out of a problem with
 * continuous time.
 *
 * Until this pass, events, processes and invariants are actions like any
 * other, and the passes before it need them to be: reachability, the numeric
 * bounds and the mutexes all have to see every way a fluent can change. A
 * process stands there for "increase x by its rate", and however long it runs,
 * the values it gives x lie in the interval that repeating that increase spans.
 *
 * After it, `problem` has only the actions, which any strategy can encode, and
 * `hybrid` has the rest, which HappeningPlanner encodes around them.
 *
 * Two artifacts do not carry over:
 *   - lower_bound counts steps of one action or event each, and a happening can
 *     hold several, so it is reset;
 *   - mutexes and bounds hold along every *sequence* of transitions. Events that
 *     are enabled at the same time fire together, which is a sequence only if
 *     they do not interfere, so they are dropped if any two events do.
 */
class HybridSplitPass : public Pass {
public:
    void apply(PreprocessedProblem& result) const override;
    std::string name() const override { return "hybrid-split"; }
};

} // namespace rantanplan
