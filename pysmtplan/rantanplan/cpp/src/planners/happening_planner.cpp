#include "happening_planner.hpp"
#include "../analysis/event_cascade.hpp"
#include "../config/config.hpp"
#include "../encoders/parallelism/event_semantics.hpp"
#include "../util/logger.hpp"
#include "../util/stats.hpp"

namespace rantanplan {

HappeningPlanner::HappeningPlanner(const Problem& problem, BaseEncoder& encoder, z3::context& ctx,
                                   const HybridDynamics& hybrid)
    : IncrementalHorizonPlanner(problem, encoder, ctx), hybrid_(hybrid),
      event_encoder_(hybrid.events, ctx, std::make_unique<EventSemantics>()),
      flow_encoder_(hybrid, encoder, ctx, Config::instance().hybrid.epsilon),
      event_rounds_(Config::instance().hybrid.event_rounds) {
    if (event_rounds_ == 0) event_rounds_ = event_cascade_rounds(hybrid.events);
    Stats::instance().set("hybrid.event_rounds", event_rounds_);
    Logger::instance().component(VerbosityLevel::INFO, "Happenings", {
        {"event rounds", std::to_string(event_rounds_)},
        {"arithmetic", flow_encoder_.is_nonlinear() ? "nonlinear" : "linear"}
    });
}

void HappeningPlanner::consume_artifacts(PreprocessedProblem& artifacts) {
    // The logic hint: what the flows add is linear at best, and a nonlinear
    // formula needs Z3's default solver.
    arithmetic_profile_ = flow_encoder_.is_nonlinear() ||
                          artifacts.arithmetic_profile == ArithmeticProfile::NONLINEAR
        ? ArithmeticProfile::NONE
        : ArithmeticProfile::LINEAR;
}

void HappeningPlanner::add_events() {
    if (hybrid_.events.actions().empty()) return;
    for (int round = 0; round < event_rounds_; ++round) {
        add_timestep_constraints(solver_, event_encoder_, nullptr, now_++, /*prefix_monotone=*/false);
    }
    for (const Action& event : hybrid_.events.actions()) {
        solver_.add(event.has_precondition()
            ? !encoder_.convert_expr_id_to_z3(event.precondition_id(), now_)
            : ctx_.bool_val(false));
    }
}

void HappeningPlanner::extend(int h) {
    if (h == 0) {
        solver_.add(flow_encoder_.encode_invariants(now_));
    } else {
        solver_.add(flow_encoder_.encode_flow(now_));
        flows_.push_back(now_++);
        solver_.add(flow_encoder_.encode_invariants(now_));
    }
    if (h == 0 || flow_encoder_.can_enable_events()) add_events();

    add_timestep_constraints(solver_, encoder_, propagator_strategy_.get(), now_,
                             /*prefix_monotone=*/false);
    steps_.push_back(now_++);
    add_events();
    solver_.add(flow_encoder_.encode_invariants(now_));
}

z3::expr HappeningPlanner::encode_goal(int) {
    return encoder_.encode_goal(now_);
}

Plan HappeningPlanner::extract_plan(const z3::model& model, int h) const {
    Plan plan;
    z3::expr time = ctx_.real_val(0);
    for (int i = 0; i < h; ++i) {
        if (i > 0) time = time + flow_encoder_.duration(flows_[i - 1]);
        encoder_.extract_step(model, steps_[i], plan);
        z3::expr value = model.eval(time, true).simplify();
        // An irrational time has no exact rational: give a close one.
        if (value.is_algebraic()) {
            value = value.algebraic_lower(30);
            plan.set_rounded();
        }
        plan.stamp(Z3_get_numeral_string(ctx_, value));
    }
    return plan;
}

} // namespace rantanplan
