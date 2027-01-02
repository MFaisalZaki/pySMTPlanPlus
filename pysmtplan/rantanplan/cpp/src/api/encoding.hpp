#pragma once

#include "encoders/base_encoder.hpp"
#include "planners/incremental_horizon_planner.hpp"
#include "preprocessing/preprocessed_problem.hpp"
#include "z3++.h"

#include <memory>
#include <string>
#include <vector>

namespace rantanplan::api {

/**
 * @brief The SMT formula of a problem, one horizon after another, for a caller
 * that searches by itself.
 *
 * Where solve() returns a plan, this hands out what it would have asked Z3, so
 * that the caller can add constraints of its own, ask for plan after plan, and
 * keep one solver through it all. The preprocessing keeps every fluent and
 * every action that can ever apply (PreprocessorOptions::keep_all).
 *
 * The formulas are made in a context of this object and translated to the
 * caller's. Each vector returned belongs to the target context, with no
 * reference held: take one before the next call on that context.
 *
 * A horizon counts steps, or happenings in a problem with continuous time.
 */
class Encoding {
public:
    /// Uses the Config as it is now: the strategy must need no propagator.
    explicit Encoding(Problem problem);

    /// Whether no plan exists, whatever its length (up to max_steps). Then
    /// there are no formulas, actions or atoms.
    bool unsolvable() const { return !planner_; }

    /// What each element of actions_at() is: the name and the arguments.
    std::vector<std::vector<std::string>> actions() const;
    /// What each element of state_at() is: the fluent and the arguments.
    std::vector<std::vector<std::string>> atoms() const;

    /// Go to the next horizon (the first is 1). Returns what that adds.
    Z3_ast_vector extend(Z3_context target);
    /// The goal at the current horizon, as one element.
    Z3_ast_vector goal(Z3_context target);
    /// The state that the current horizon ends in; before any, the first one.
    Z3_ast_vector state(Z3_context target);
    /// Whether each action happens in the step the current horizon added.
    Z3_ast_vector steps(Z3_context target);
    /// The time from the actions of the horizon before to those of this one:
    /// one element, or none for a problem without continuous time.
    Z3_ast_vector waiting(Z3_context target);

private:
    Z3_ast_vector give(const z3::expr_vector& formulas, Z3_context target);

    PreprocessedProblem pre_;
    z3::context ctx_;
    std::unique_ptr<BaseEncoder> encoder_;
    std::unique_ptr<IncrementalHorizonPlanner> planner_;
    std::vector<ExprID> atoms_;
    unsigned given_ = 0;  ///< how many assertions extend() has returned
    int horizon_ = 0;
};

} // namespace rantanplan::api
