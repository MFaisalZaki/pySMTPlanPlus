#pragma once

#include "../encoders/chained_grounded_encoder.hpp"
#include "../encoders/flow_encoder.hpp"
#include "incremental_horizon_planner.hpp"

#include <memory>
#include <vector>

namespace rantanplan {

/**
 * @brief Plans with continuous time: the encoding of SMTPlan+ around any
 * strategy's encoding of the actions.
 *
 * The horizon counts happenings, the instants at which something changes at
 * once. Each takes a run of consecutive timesteps:
 *
 *     happening 0                        happening 1
 *     events* | actions | events* | flow | events* | actions | events* | ...
 *     `-- FlowEncoder ------------------'
 *
 *   - actions: one step of the strategy's own encoder, with its parallelism,
 *     symmetries, state constraints and propagators, all as in a classical
 *     problem. Nothing in them knows about time.
 *   - events*: rounds of events (EventSemantics), until none is enabled. Those
 *     before the actions are set off by the time that has passed (at time 0, by
 *     the initial state), those after by the actions.
 *   - flow: time passes, and processes act (FlowEncoder).
 *
 * The goal is checked at the end of the last happening, and the time of an
 * action is the sum of the flows before it.
 */
class HappeningPlanner : public IncrementalHorizonPlanner {
public:
    HappeningPlanner(const Problem& problem, BaseEncoder& encoder, z3::context& ctx,
                     const HybridDynamics& hybrid);

    void consume_artifacts(PreprocessedProblem& artifacts) override;

    void grow(int h) override { extend(h); }
    int state_step(int) const override { return now_; }
    int action_step(int h) const override { return steps_[h - 1]; }
    std::optional<z3::expr> waiting(int h) const override {
        return h > 1 ? flow_encoder_.duration(flows_[h - 2]) : ctx_.real_val(0);
    }

protected:
    int first_horizon() const override { return 1; }
    void extend(int h) override;
    z3::expr encode_goal(int h) override;
    Plan extract_plan(const z3::model& model, int h) const override;

private:
    /// Add the rounds of events of one instant, after which none is enabled.
    void add_events();

    const HybridDynamics& hybrid_;
    ChainedGroundedEncoder event_encoder_;
    FlowEncoder flow_encoder_;
    int event_rounds_;

    int now_ = 0;             ///< the last timestep so far
    std::vector<int> steps_;  ///< per happening, the timestep of its actions
    std::vector<int> flows_;  ///< the timestep of the flow after each happening
};

} // namespace rantanplan
