#include "event_semantics.hpp"
#include "../../z3core/grounded_encoding_visitor.hpp"

#include <map>
#include <vector>

namespace rantanplan {

z3::expr EventSemantics::encode_parallelism(int timestep) {
    GroundedEncodingVisitor visitor(*ctx_, problem_, variable_factory_);
    z3::expr_vector happens(*ctx_);
    for (const Action& event : problem_->actions()) {
        z3::expr var = variable_factory_->get_action_variable(event, timestep);
        happens.push_back(event.has_precondition()
            ? z3::implies(visitor.convert_from_pool(event.precondition_id(), timestep), var)
            : var);
    }
    encode_agreement(timestep, happens);
    return z3::mk_and(happens);
}

void EventSemantics::encode_agreement(int timestep, z3::expr_vector& constraints) {
    GroundedEncodingVisitor visitor(*ctx_, problem_, variable_factory_);
    struct Write {
        const Action* event;
        const EffectExpression* effect;
    };
    std::map<ExprID, std::vector<Write>> writes;
    for (const Action& event : problem_->actions()) {
        for (const Effect& effect : event.effects()) {
            const ExprID fluent = effect.effect_expression().fluent_id();
            // The effects on a Boolean are implications, which disagree by themselves.
            if (!problem_->type_for_id(fluent)->is_bool())
                writes[fluent].push_back({&event, &effect.effect_expression()});
        }
    }
    auto applies = [&](const Write& w) {
        z3::expr var = variable_factory_->get_action_variable(*w.event, timestep);
        return w.effect->is_conditional()
            ? var && visitor.convert_from_pool(w.effect->condition_id(), timestep)
            : var;
    };
    using Kind = EffectExpression::Kind;
    for (const auto& [fluent, all] : writes) {
        for (size_t i = 0; i < all.size(); ++i) {
            for (size_t j = i + 1; j < all.size(); ++j) {
                const Write &a = all[i], &b = all[j];
                const int assigns = (a.effect->kind() == Kind::ASSIGN) + (b.effect->kind() == Kind::ASSIGN);
                if (a.event == b.event || assigns == 0) continue;
                z3::expr agree = ctx_->bool_val(true);
                if (assigns == 2) {
                    agree = visitor.convert_from_pool(a.effect->value_id(), timestep) ==
                            visitor.convert_from_pool(b.effect->value_id(), timestep);
                } else {
                    const Write& change = a.effect->kind() == Kind::ASSIGN ? b : a;
                    agree = visitor.convert_from_pool(change.effect->value_id(), timestep) == 0;
                }
                constraints.push_back(z3::implies(applies(a) && applies(b), agree));
            }
        }
    }
}

} // namespace rantanplan
