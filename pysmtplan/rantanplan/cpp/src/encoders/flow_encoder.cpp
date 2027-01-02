#include "flow_encoder.hpp"
#include "../util/unsupported_problem_error.hpp"

#include <algorithm>
#include <set>

namespace rantanplan {

static constexpr int kInProgress = -1;

FlowEncoder::FlowEncoder(const HybridDynamics& hybrid, BaseEncoder& states, z3::context& ctx,
                         const std::string& epsilon)
    : problem_(hybrid.flows), pool_(hybrid.flows.pool()), states_(states), ctx_(ctx),
      epsilon_(ctx.real_val(epsilon.c_str())) {
    for (const Action& a : problem_.actions()) {
        if (problem_.kind_of(a) != TransitionKind::Process) continue;
        for (const Effect& effect : a.effects()) {
            const EffectExpression& ee = effect.effect_expression();
            if (ee.kind() == EffectExpression::Kind::ASSIGN || ee.is_conditional()) {
                throw UnsupportedProblemError(
                    "Process '" + a.label() + "' has an effect that is not an "
                    "unconditional rate of change.");
            }
            rates_[ee.fluent_id()].push_back({static_cast<int>(processes_.size()), ee.value_id(),
                                              ee.kind() == EffectExpression::Kind::DECREASE});
        }
        processes_.emplace_back(&a, Condition{});
    }

    // Every rate is known: degrees are defined from here on.
    for (const auto& [fluent, rates] : rates_) {
        nonlinear_ |= degree(fluent) > 1;
        for (const Rate& rate : rates) nonlinear_ |= !pool_.is_constant(rate.value);
    }
    for (auto& [process, condition] : processes_) condition = split(*process);
    for (const Action& a : problem_.actions())
        if (problem_.kind_of(a) == TransitionKind::Invariant) invariants_.emplace_back(&a, split(a));
    for (const Action& a : hybrid.events.actions()) {
        Condition condition = split(a);
        if (!condition.changing.empty()) watched_events_.emplace_back(&a, std::move(condition));
    }
}

// ============================================================================
// Static structure
// ============================================================================

int FlowEncoder::degree(ExprID e) {
    if (auto it = degrees_.find(e); it != degrees_.end()) {
        if (it->second == kInProgress) {
            throw UnsupportedProblemError(
                "The rate of change of '" + pool_.to_string(e) + "' depends on itself: "
                "only change that is polynomial in time is supported.");
        }
        return it->second;
    }
    degrees_[e] = kInProgress;

    int result = 0;
    if (auto it = rates_.find(e); it != rates_.end()) {
        for (const Rate& rate : it->second) result = std::max(result, degree(rate.value) + 1);
    } else if (pool_.is_function_application(e)) {
        std::vector<int> args;
        for (ExprID a : pool_.arguments(e)) args.push_back(degree(a));
        const int highest = args.empty() ? 0 : *std::max_element(args.begin(), args.end());
        switch (pool_.op(e)) {
            case ExprOperator::MULTIPLY:
                for (int d : args) result += d;
                break;
            case ExprOperator::DIVIDE:
                if (args.back() > 0) {
                    throw UnsupportedProblemError(
                        "'" + pool_.to_string(e) + "' divides by something that changes "
                        "with time: only change that is polynomial in time is supported.");
                }
                result = args.front();
                break;
            case ExprOperator::PLUS: case ExprOperator::MINUS:
            case ExprOperator::EQUALS: case ExprOperator::LESS_EQUAL: case ExprOperator::LESS_THAN:
            case ExprOperator::GREATER_EQUAL: case ExprOperator::GREATER_THAN:
            case ExprOperator::AND: case ExprOperator::OR: case ExprOperator::NOT:
            case ExprOperator::IMPLIES: case ExprOperator::IFF:
                result = highest;  // of a condition: 0 iff time cannot change it
                break;
            default:
                if (highest > 0) {
                    throw UnsupportedProblemError(
                        "'" + pool_.to_string(e) + "' reads something that changes with "
                        "time through an operator that is not supported there.");
                }
        }
    }
    return degrees_[e] = result;
}

FlowEncoder::Condition FlowEncoder::split(const Action& transition) {
    Condition condition;
    if (!transition.has_precondition()) return condition;
    const ExprID pre = transition.precondition_id();
    std::vector<ExprID> conjuncts{pre};
    if (pool_.is_and(pre)) conjuncts.assign(pool_.arguments(pre).begin(), pool_.arguments(pre).end());
    for (ExprID c : conjuncts) {
        nonlinear_ |= degree(c) > 1;
        (changes(c) ? condition.changing : condition.constant).push_back(c);
    }
    return condition;
}

// ============================================================================
// Polynomials
// ============================================================================

z3::expr FlowEncoder::real_at(ExprID e, int t) {
    z3::expr value = at(e, t);
    return value.is_int() ? z3::to_real(value) : value;
}

void FlowEncoder::add_to(Polynomial& sum, const Polynomial& p, bool negate) const {
    for (const auto& [guards, coefficients] : p) {
        auto& into = sum[guards];
        for (size_t k = 0; k < coefficients.size(); ++k) {
            const z3::expr c = negate ? -coefficients[k] : coefficients[k];
            if (k < into.size()) into[k] = into[k] + c;
            else into.push_back(c);
        }
    }
}

FlowEncoder::Polynomial FlowEncoder::multiply(const Polynomial& a, const Polynomial& b) const {
    Polynomial product;
    for (const auto& [ga, ca] : a) {
        for (const auto& [gb, cb] : b) {
            std::set<int> guards(ga.begin(), ga.end());
            guards.insert(gb.begin(), gb.end());
            std::vector<z3::expr> coefficients(ca.size() + cb.size() - 1, ctx_.real_val(0));
            for (size_t i = 0; i < ca.size(); ++i)
                for (size_t j = 0; j < cb.size(); ++j)
                    coefficients[i + j] = coefficients[i + j] + ca[i] * cb[j];
            add_to(product, {{{guards.begin(), guards.end()}, coefficients}}, false);
        }
    }
    return product;
}

FlowEncoder::Polynomial FlowEncoder::derive(const Polynomial& p) const {
    Polynomial derivative;
    for (const auto& [guards, coefficients] : p) {
        std::vector<z3::expr> derived;
        for (size_t k = 1; k < coefficients.size(); ++k)
            derived.push_back(ctx_.real_val(static_cast<int>(k)) * coefficients[k]);
        if (derived.empty()) derived.push_back(ctx_.real_val(0));
        derivative.emplace(guards, std::move(derived));
    }
    return derivative;
}

int FlowEncoder::degree_of(const Polynomial& p) {
    size_t length = 1;
    for (const auto& [guards, coefficients] : p) length = std::max(length, coefficients.size());
    return static_cast<int>(length) - 1;
}

const FlowEncoder::Polynomial& FlowEncoder::polynomial(ExprID e, Flow& flow) {
    auto it = flow.polynomials.find(e);
    if (it == flow.polynomials.end()) it = flow.polynomials.emplace(e, build_polynomial(e, flow)).first;
    return it->second;
}

FlowEncoder::Polynomial FlowEncoder::build_polynomial(ExprID e, Flow& flow) {
    if (!changes(e)) return {{{}, {real_at(e, flow.t)}}};

    Polynomial result;
    if (auto it = rates_.find(e); it != rates_.end()) {
        result = {{{}, {real_at(e, flow.t)}}};
        for (const Rate& rate : it->second) {
            Polynomial change;
            for (const auto& [guards, coefficients] : polynomial(rate.value, flow)) {
                std::set<int> with(guards.begin(), guards.end());
                if (processes_[rate.process].first->has_precondition()) with.insert(rate.process);
                std::vector<z3::expr> integral{ctx_.real_val(0)};
                for (size_t k = 0; k < coefficients.size(); ++k)
                    integral.push_back(coefficients[k] * ctx_.real_val(1, static_cast<int>(k) + 1));
                add_to(change, {{{with.begin(), with.end()}, integral}}, false);
            }
            add_to(result, change, rate.negated);
        }
        return result;
    }

    const auto args = pool_.arguments(e);
    switch (pool_.op(e)) {
        case ExprOperator::PLUS:
            for (ExprID a : args) add_to(result, polynomial(a, flow), false);
            return result;
        case ExprOperator::MINUS:
            if (args.size() == 1) {
                add_to(result, polynomial(args[0], flow), true);
                return result;
            }
            for (size_t i = 0; i < args.size(); ++i) add_to(result, polynomial(args[i], flow), i > 0);
            return result;
        case ExprOperator::MULTIPLY:
            result = polynomial(args[0], flow);
            for (size_t i = 1; i < args.size(); ++i) result = multiply(result, polynomial(args[i], flow));
            return result;
        case ExprOperator::DIVIDE:
            return multiply(polynomial(args[0], flow),
                            {{{}, {ctx_.real_val(1) / real_at(args[1], flow.t)}}});
        default:
            throw std::logic_error("FlowEncoder: no polynomial for " + pool_.to_string(e));
    }
}

z3::expr FlowEncoder::value_at_start(const Polynomial& p, Flow& flow) const {
    z3::expr sum = ctx_.real_val(0);
    for (const auto& [guards, coefficients] : p) {
        z3::expr_vector all(ctx_);
        for (int g : guards) all.push_back(flow.runs[g]);
        sum = sum + (guards.empty() ? coefficients[0]
                                    : z3::ite(z3::mk_and(all), coefficients[0], ctx_.real_val(0)));
    }
    return sum.simplify();
}

z3::expr FlowEncoder::value_at_end(const Polynomial& p, Flow& flow) const {
    z3::expr sum = ctx_.real_val(0);
    for (const auto& [guards, coefficients] : p) {
        z3::expr term = ctx_.real_val(0);
        for (size_t k = 0; k < coefficients.size(); ++k) {
            while (flow.powers.size() <= k)
                flow.powers.push_back(flow.powers.back() * duration(flow.t));
            term = term + coefficients[k] * flow.powers[static_cast<unsigned>(k)];
        }
        z3::expr_vector all(ctx_);
        for (int g : guards) all.push_back(flow.runs[g]);
        sum = sum + (guards.empty() ? term : z3::ite(z3::mk_and(all), term, ctx_.real_val(0)));
    }
    return sum.simplify();
}

// ============================================================================
// Conditions in between
// ============================================================================

z3::expr FlowEncoder::keeps_sign(const Polynomial& g, const z3::expr& start, const z3::expr& end,
                                 Flow& flow) {
    z3::expr positive = start >= 0 && end >= 0;
    z3::expr negative = start <= 0 && end <= 0;
    const int degree = degree_of(g);
    if (degree < 2) return positive || negative;

    const Polynomial slope = derive(g);
    const z3::expr slope_start = value_at_start(slope, flow);
    const z3::expr slope_end = value_at_end(slope, flow);
    z3::expr steady = (positive && !(slope_start < 0 && slope_end > 0)) ||
                      (negative && !(slope_start > 0 && slope_end < 0));
    if (degree > 2) {
        const Polynomial bend = derive(slope);
        steady = steady && keeps_sign(bend, value_at_start(bend, flow), value_at_end(bend, flow), flow);
    }
    return steady;
}

z3::expr FlowEncoder::in_between(ExprID e, Flow& flow, z3::expr_vector& steady) {
    if (!changes(e)) return at(e, flow.t);

    const auto args = pool_.arguments(e);
    const ExprOperator op = pool_.op(e);
    switch (op) {
        case ExprOperator::AND: case ExprOperator::OR: {
            z3::expr_vector parts(ctx_);
            for (ExprID a : args) parts.push_back(in_between(a, flow, steady));
            return op == ExprOperator::AND ? z3::mk_and(parts) : z3::mk_or(parts);
        }
        case ExprOperator::NOT:
            return !in_between(args[0], flow, steady);
        case ExprOperator::IMPLIES:
            return z3::implies(in_between(args[0], flow, steady), in_between(args[1], flow, steady));
        case ExprOperator::IFF:
            return in_between(args[0], flow, steady) == in_between(args[1], flow, steady);
        default: break;
    }

    // A comparison: the sign of g = lhs - rhs.
    Polynomial g = polynomial(args[0], flow);
    add_to(g, polynomial(args[1], flow), true);
    const z3::expr start = real_at(args[0], flow.t) - real_at(args[1], flow.t);
    const z3::expr end = real_at(args[0], flow.t + 1) - real_at(args[1], flow.t + 1);
    steady.push_back(keeps_sign(g, start, end, flow));

    z3::expr above = start > 0 || end > 0;
    z3::expr below = start < 0 || end < 0;
    if (degree_of(g) >= 2) {  // 0 at both ends, and a bulge in between
        const z3::expr slope = value_at_start(derive(g), flow);
        above = above || (start == 0 && end == 0 && slope > 0);
        below = below || (start == 0 && end == 0 && slope < 0);
    }
    switch (op) {
        case ExprOperator::GREATER_THAN:  return above;
        case ExprOperator::GREATER_EQUAL: return !below;
        case ExprOperator::LESS_THAN:     return below;
        case ExprOperator::LESS_EQUAL:    return !above;
        case ExprOperator::EQUALS:        return !above && !below;
        default: throw std::logic_error("FlowEncoder: not a condition: " + pool_.to_string(e));
    }
}

z3::expr FlowEncoder::holds_in_between(const Condition& c, Flow& flow, z3::expr_vector& constraints) {
    z3::expr_vector constant(ctx_), changing(ctx_), steady(ctx_);
    for (ExprID e : c.constant) constant.push_back(at(e, flow.t));
    for (ExprID e : c.changing) changing.push_back(in_between(e, flow, steady));
    const z3::expr relevant = z3::mk_and(constant);
    if (!steady.empty()) constraints.push_back(z3::implies(relevant, z3::mk_and(steady)));
    return relevant && z3::mk_and(changing);
}

// ============================================================================
// The transition
// ============================================================================

z3::expr FlowEncoder::duration(int t) const {
    return ctx_.real_const(("duration!" + std::to_string(t)).c_str());
}

z3::expr FlowEncoder::encode_flow(int t) {
    Flow flow{t, z3::expr_vector(ctx_), {}, {}};
    flow.powers.push_back(ctx_.real_val(1));
    for (size_t p = 0; p < processes_.size(); ++p) {
        flow.runs.push_back(ctx_.bool_const(
            ("runs!" + std::to_string(p) + "!" + std::to_string(t)).c_str()));
    }

    z3::expr_vector constraints(ctx_);
    constraints.push_back(duration(t) >= epsilon_);

    for (size_t p = 0; p < processes_.size(); ++p) {
        const auto& [process, condition] = processes_[p];
        constraints.push_back(flow.runs[p] == holds_in_between(condition, flow, constraints));
    }
    for (const auto& [event, condition] : watched_events_) {
        // Not enabled, but for a strict condition on the shortest step: then
        // the event happens at its end.
        constraints.push_back(z3::implies(
            holds_in_between(condition, flow, constraints),
            duration(t) == epsilon_ && at(event->precondition_id(), t + 1)));
    }
    for (const auto& [invariant, condition] : invariants_) {
        constraints.push_back(!holds_in_between(condition, flow, constraints));
    }
    for (ExprID fluent : problem_.grounded_fluents()) {
        constraints.push_back(at(fluent, t + 1) ==
            (rates_.count(fluent) ? value_at_end(polynomial(fluent, flow), flow) : at(fluent, t)));
    }
    return z3::mk_and(constraints);
}

z3::expr FlowEncoder::encode_invariants(int t) {
    z3::expr_vector hold(ctx_);
    for (const auto& [invariant, condition] : invariants_)
        hold.push_back(invariant->has_precondition() ? !at(invariant->precondition_id(), t)
                                                     : ctx_.bool_val(false));
    return z3::mk_and(hold);
}

} // namespace rantanplan
