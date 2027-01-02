#pragma once

#include "../problem/problem.hpp"
#include "../problem/plan.hpp"
#include "../encoders/base_encoder.hpp"
#include "base_planner.hpp"
#include "propagators/propagator_strategy.hpp"
#include <z3++.h>
#include <memory>
#include <optional>

// Incremental-horizon search: grow the horizon step by step, re-checking
// satisfiability until a plan is found (any parallelism semantics).
namespace rantanplan {

class IncrementalHorizonPlanner : public BasePlanner {
public:
    // Constructor
    IncrementalHorizonPlanner(const Problem& problem, BaseEncoder& encoder, z3::context& ctx);

    // Constructor with propagator support
    IncrementalHorizonPlanner(const Problem& problem, BaseEncoder& encoder, z3::context& ctx,
                     std::unique_ptr<PropagatorStrategy> propagator);

    // BasePlanner interface implementation
    Plan search() override;

    // For whoever takes the formula instead of searching (api::Encoding).
    // Nothing breaks symmetries here: every plan of h steps, empty ones
    // included, is a model of the formula of horizon h.

    /// Add the initial state. Call once, before grow().
    void begin() { solver_.add(encoder_.encode_initial_state()); }
    /// Extend the formula from horizon h to horizon h+1.
    virtual void grow(int h);
    /// The goal at the horizon h reached last.
    z3::expr goal_at(int h) { return encode_goal(h); }
    /// The timestep of the state that horizon h ends in.
    virtual int state_step(int h) const { return h; }
    /// The timestep of the actions that horizon h added.
    virtual int action_step(int h) const { return h - 1; }
    /// How much time passes before the actions that horizon h added, from
    /// those before them; nothing for a problem without continuous time.
    virtual std::optional<z3::expr> waiting(int h) const { (void)h; return std::nullopt; }

protected:
    // What a horizon is. Here horizon h is h steps, so a plan for it is read
    // from steps 0..h-1 and its goal holds at timestep h; HappeningPlanner
    // counts happenings instead. The search loop is the same.

    /// The first horizon to check.
    virtual int first_horizon() const;
    /// Extend the formula from horizon h to horizon h+1.
    virtual void extend(int h);
    /// The goal at horizon h.
    virtual z3::expr encode_goal(int h);
    /// The plan of a model of horizon h.
    virtual Plan extract_plan(const z3::model& model, int h) const;

private:
    // Debug method to output constraints for a given timestep
    void debug_output_constraints();
};

} // namespace rantanplan
