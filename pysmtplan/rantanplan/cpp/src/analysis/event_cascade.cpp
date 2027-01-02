#include "event_cascade.hpp"
#include "graph.hpp"
#include "../problem/visitors/fluent_collector.hpp"

#include <algorithm>
#include <optional>
#include <unordered_map>
#include <unordered_set>

namespace rantanplan {

namespace {

/// What is known of a state right after an event: the constants it assigned.
class AfterEvent {
public:
    AfterEvent(const Action& event, const Problem& problem)
        : problem_(problem), pool_(problem.pool()) {
        for (const Effect& effect : event.effects()) {
            const EffectExpression& ee = effect.effect_expression();
            written_.insert(ee.fluent_id());
            if (ee.kind() == EffectExpression::Kind::ASSIGN && !ee.is_conditional() &&
                pool_.is_constant(ee.value_id())) {
                assigned_[ee.fluent_id()] = ee.value_id();
            }
        }
    }

    /// Whether the event can make `condition` (a conjunction) true: none of
    /// its conjuncts is false afterwards, and one reads what the event wrote.
    bool can_enable(ExprID condition) const {
        std::vector<ExprID> conjuncts = pool_.is_and(condition)
            ? std::vector<ExprID>(pool_.arguments(condition).begin(), pool_.arguments(condition).end())
            : std::vector<ExprID>{condition};
        bool changes = false;
        for (ExprID c : conjuncts) {
            FluentCollector reads(problem_);
            reads.collect_from_id(c);
            const auto& fluents = reads.get_fluents();
            if (std::none_of(fluents.begin(), fluents.end(),
                             [&](ExprID f) { return written_.count(f) > 0; })) continue;
            if (truth(c) == false) return false;
            changes = true;
        }
        return changes;
    }

private:
    std::optional<bool> truth(ExprID e) const {
        if (pool_.is_constant(e) && pool_.payload_is_bool(e)) return pool_.payload_bool(e);
        if (pool_.is_state_variable(e)) {
            auto it = assigned_.find(e);
            if (it == assigned_.end()) return std::nullopt;
            return truth(it->second);
        }
        if (!pool_.is_function_application(e)) return std::nullopt;
        switch (pool_.op(e)) {
            case ExprOperator::NOT: {
                auto v = truth(pool_.argument(e, 0));
                return v ? std::optional<bool>(!*v) : std::nullopt;
            }
            case ExprOperator::AND: return all(e, true);
            case ExprOperator::OR:  return all(e, false);
            case ExprOperator::LESS_EQUAL:    return compare_sides(e, [](int c) { return c <= 0; });
            case ExprOperator::LESS_THAN:     return compare_sides(e, [](int c) { return c < 0; });
            case ExprOperator::GREATER_EQUAL: return compare_sides(e, [](int c) { return c >= 0; });
            case ExprOperator::GREATER_THAN:  return compare_sides(e, [](int c) { return c > 0; });
            case ExprOperator::EQUALS:        return compare_sides(e, [](int c) { return c == 0; });
            default: return std::nullopt;
        }
    }

    /// And (unit = true) or or (unit = false) of the arguments of `e`.
    std::optional<bool> all(ExprID e, bool unit) const {
        bool known = true;
        for (ExprID a : pool_.arguments(e)) {
            auto v = truth(a);
            if (v && *v != unit) return !unit;
            known &= v.has_value();
        }
        return known ? std::optional<bool>(unit) : std::nullopt;
    }

    template <class Holds>
    std::optional<bool> compare_sides(ExprID e, Holds holds) const {
        auto a = number(pool_.argument(e, 0)), b = number(pool_.argument(e, 1));
        if (!a || !b) return std::nullopt;
        return holds(compare(*a, *b));
    }

    /// The value of a side that is a constant or a fluent just assigned one.
    std::optional<Rational> number(ExprID e) const {
        if (auto it = assigned_.find(e); it != assigned_.end()) e = it->second;
        if (!pool_.is_constant(e)) return std::nullopt;
        if (pool_.payload_is_int(e)) return Rational::of(pool_.payload_int(e));
        if (pool_.payload_is_real(e)) return pool_.payload_real(e);
        return std::nullopt;
    }

    const Problem& problem_;
    const ExprPool& pool_;
    std::unordered_set<ExprID> written_;
    std::unordered_map<ExprID, ExprID> assigned_;
};

} // namespace

int event_cascade_rounds(const Problem& events) {
    const auto& all = events.actions();
    if (all.empty()) return 0;

    Graph enables(all.size());
    bool cyclic = false;
    for (const Action& first : all) {
        const AfterEvent after(first, events);
        for (const Action& next : all) {
            if (!next.has_precondition() || !after.can_enable(next.precondition_id())) continue;
            if (first.id() == next.id()) cyclic = true;
            else enables.add_edge(first.id(), next.id());
        }
    }

    // The longest path over the components, which are numbered so that an edge
    // leads to a smaller number: when a component is reached, all after it are done.
    const std::vector<std::vector<int>> components = enables.compute_strongly_connected_components();
    std::vector<int> component_of(all.size());
    for (size_t c = 0; c < components.size(); ++c)
        for (int e : components[c]) component_of[e] = static_cast<int>(c);

    std::vector<int> longest(components.size());
    int rounds = 0;
    for (size_t c = 0; c < components.size(); ++c) {
        int after = 0;
        for (int e : components[c])
            for (int next : enables.get_neighbours(e))
                if (component_of[next] != static_cast<int>(c))
                    after = std::max(after, longest[component_of[next]]);
        longest[c] = static_cast<int>(components[c].size()) + after;
        cyclic |= components[c].size() > 1;
        rounds = std::max(rounds, longest[c]);
    }
    return rounds + (cyclic ? 1 : 0);
}

} // namespace rantanplan
