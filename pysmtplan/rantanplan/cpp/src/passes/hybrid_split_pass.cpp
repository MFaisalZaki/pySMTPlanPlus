#include "hybrid_split_pass.hpp"
#include "../analysis/eager_interference_analysis.hpp"
#include "../util/logger.hpp"

#include <initializer_list>

namespace rantanplan {

/// `problem` with only its transitions of the given kinds.
static Problem restrict_to(const Problem& problem, std::initializer_list<TransitionKind> kinds) {
    std::vector<size_t> removed;
    for (size_t i = 0; i < problem.action_count(); ++i) {
        bool keep = false;
        for (TransitionKind kind : kinds) keep |= problem.kind_of(problem.action(i)) == kind;
        if (!keep) removed.push_back(i);
    }
    return problem.without_actions(removed);
}

void HybridSplitPass::apply(PreprocessedProblem& result) const {
    HybridDynamics hybrid{
        restrict_to(result.problem, {TransitionKind::Event}),
        restrict_to(result.problem, {TransitionKind::Process, TransitionKind::Invariant})};

    if (hybrid.events.action_count() > 1 &&
        EagerInterferenceAnalysis(hybrid.events).get_interference_graph().num_edges() > 0) {
        result.state_constraints.mutexes.clear();
        result.state_constraints.bounds.clear();
    }
    result.lower_bound = 0;
    result.problem = restrict_to(result.problem, {TransitionKind::Action});

    Logger::instance().component(VerbosityLevel::INFO, "HybridSplit", {
        {"actions", std::to_string(result.problem.action_count())},
        {"events", std::to_string(hybrid.events.action_count())},
        {"processes and invariants", std::to_string(hybrid.flows.action_count())}
    });
    result.hybrid = std::move(hybrid);
}

} // namespace rantanplan
