#include "encoding.hpp"

#include "api/solver_api.hpp"
#include "api/strategy_factory.hpp"
#include "config/config.hpp"
#include "config/strategy_registry.hpp"
#include "util/unsupported_problem_error.hpp"

#include <unordered_set>

namespace rantanplan::api {

Encoding::Encoding(Problem problem) {
    const auto& config = Config::instance();
    StrategySpec spec = StrategyRegistry::get(config.planner.strategy);
    spec.planner = resolve_planner_kind(parse_search_mode(config.planner.mode), spec);
    if (spec.planner != PlannerKind::Sequential || !spec.propagator.empty()) {
        throw std::invalid_argument("The encoding of strategy '" + config.planner.strategy +
                                    "' is not complete without its own search; use one "
                                    "such as seq, f or e");
    }

    auto options = PreprocessorOptions::from_config(config);
    options.keep_all = true;
    pre_ = preprocess(std::move(problem), options);
    if (pre_.proven_unsolvable || pre_.no_plan_within_step_limit) return;

    StrategyFactory::adjust_spec(spec, pre_.problem);
    StrategyFactory::validate(spec, config.planner.strategy, config.planner.horizon_schedule);
    encoder_ = StrategyFactory::create_encoder(spec, pre_, ctx_);
    auto planner = StrategyFactory::create_planner(spec, pre_, *encoder_, ctx_);
    planner_.reset(dynamic_cast<IncrementalHorizonPlanner*>(planner.get()));
    if (!planner_) throw std::logic_error("the sequential planner kind is not incremental");
    planner.release();

    // With continuous time some fluents occur in events or processes only.
    std::unordered_set<ExprID> seen;
    auto collect = [&](const Problem& part) {
        for (ExprID atom : part.grounded_fluents()) {
            if (seen.insert(atom).second) atoms_.push_back(atom);
        }
    };
    collect(pre_.problem);
    if (pre_.hybrid) {
        collect(pre_.hybrid->events);
        collect(pre_.hybrid->flows);
    }
    planner_->begin();
}

std::vector<std::vector<std::string>> Encoding::actions() const {
    std::vector<std::vector<std::string>> names;
    if (unsolvable()) return names;
    for (const Action& action : pre_.problem.actions()) {
        auto& name = names.emplace_back(1, action.name());
        for (const auto& parameter : action.parameters()) name.push_back(parameter.name());
    }
    return names;
}

std::vector<std::vector<std::string>> Encoding::atoms() const {
    std::vector<std::vector<std::string>> names;
    const ExprPool& pool = pre_.problem.pool();
    for (ExprID atom : atoms_) {
        auto& name = names.emplace_back(1, pool.payload_string(pool.head_symbol_id(atom)));
        for (ExprID argument : pool.arguments(atom)) {
            // An object by its name, an integer (an array index) by its digits.
            const auto& value = pool.get(argument).payload;
            const auto* number = std::get_if<int64_t>(&value);
            name.push_back(number ? std::to_string(*number) : pool.payload_string(argument));
        }
    }
    return names;
}

Z3_ast_vector Encoding::extend(Z3_context target) {
    planner_->grow(horizon_++);
    const z3::expr_vector all = planner_->get_solver().assertions();
    z3::expr_vector added(ctx_);
    for (; given_ < all.size(); ++given_) added.push_back(all[given_]);
    return give(added, target);
}

Z3_ast_vector Encoding::goal(Z3_context target) {
    z3::expr_vector goal(ctx_);
    goal.push_back(planner_->goal_at(horizon_));
    return give(goal, target);
}

Z3_ast_vector Encoding::state(Z3_context target) {
    z3::expr_vector values(ctx_);
    const int step = horizon_ == 0 ? 0 : planner_->state_step(horizon_);
    for (ExprID atom : atoms_) values.push_back(encoder_->convert_expr_id_to_z3(atom, step));
    return give(values, target);
}

Z3_ast_vector Encoding::steps(Z3_context target) {
    z3::expr_vector happens(ctx_);
    const int step = planner_->action_step(horizon_);
    for (const Action& action : pre_.problem.actions()) {
        happens.push_back(encoder_->get_variable_factory().get_action_variable(action, step));
    }
    return give(happens, target);
}

Z3_ast_vector Encoding::waiting(Z3_context target) {
    z3::expr_vector time(ctx_);
    if (auto waiting = planner_->waiting(horizon_)) time.push_back(*waiting);
    return give(time, target);
}

Z3_ast_vector Encoding::give(const z3::expr_vector& formulas, Z3_context target) {
    Z3_ast_vector translated = Z3_ast_vector_translate(ctx_, formulas, target);
    ctx_.check_error();
    return translated;
}

} // namespace rantanplan::api
