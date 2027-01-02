#pragma once

#include "../preprocessing/preprocessed_problem.hpp"
#include "base_encoder.hpp"
#include <z3++.h>

#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace rantanplan {

/**
 * @brief Encodes the passage of time between two happenings (SMTPlan+,
 * Cashmore et al., ICAPS 2016): a transition from state t to state t+1 in which
 * d units of time pass and only processes act.
 *
 * Which processes run is fixed throughout, so every numeric fluent is a
 * polynomial in time: dx/dt = v and dv/dt = a give x(s) = x + v s + a s²/2. The
 * coefficients are Z3 terms over state t. A process that may or may not run
 * guards its terms:
 *
 *     throttle:  when on:  dv/dt = a         v(s) = v + [on] a s
 *     move:                dx/dt = v         x(s) = x + v s + [on] a s²/2
 *
 * Rates must be polynomial in time and must not depend on themselves
 * (dx/dt = -x is refused with an UnsupportedProblemError).
 *
 * ---------------------------------------------------------------------------
 * CONDITIONS IN BETWEEN
 * ---------------------------------------------------------------------------
 * A process runs exactly while its condition holds, an event happens as soon as
 * its condition does, and an invariant must hold all along. So every condition
 * has to keep one truth value between the two states. For a comparison, that is
 * a statement about the sign of g = lhs - rhs on the open interval (0, d):
 *
 *   - g(0) and g(d) must not have opposite signs (they may be 0);
 *   - if g is curved, it must not turn back in between on the side where it
 *     could have crossed: a g that is >= 0 at both ends must not have a minimum
 *     inside, and one that is <= 0 no maximum. With y = (s-4)(s-6), y > 0 at 0
 *     and at 10 says nothing about y at 5.
 *   - for that to be visible at the ends, g' must turn at most once: from
 *     degree 3 on, g'' has to keep its sign in the same sense.
 *
 * Then g is 0 throughout, or strictly positive or strictly negative on all of
 * (0, d), and which one can be read from the ends. A plan that needs a change
 * in between has a happening there instead (one without an action, if need be).
 *
 * A strict condition such as x > 5 has no first instant at which it holds. If
 * time reaches x = 5, the event happens one shortest step (epsilon) later.
 */
class FlowEncoder {
public:
    /// `states` names the state variables. Throws UnsupportedProblemError if
    /// the change is not polynomial.
    FlowEncoder(const HybridDynamics& hybrid, BaseEncoder& states, z3::context& ctx,
                const std::string& epsilon);

    /// Whether the encoding multiplies variables.
    bool is_nonlinear() const { return nonlinear_; }

    /// Whether some event can become enabled just because time passes.
    bool can_enable_events() const { return !watched_events_.empty(); }

    /// Time passes from state t to state t+1.
    z3::expr encode_flow(int t);

    /// The invariants hold in state t.
    z3::expr encode_invariants(int t);

    /// How much time passes from state t to state t+1.
    z3::expr duration(int t) const;

private:
    /// A polynomial in time: for each set of processes (sorted indices into
    /// processes_) the coefficients, lowest power first, of the terms that
    /// count while all of them run.
    using Polynomial = std::map<std::vector<int>, std::vector<z3::expr>>;

    struct Rate {
        int process;   ///< index into processes_
        ExprID value;
        bool negated;
    };

    /// A condition: what cannot change as time passes, and what can. If the
    /// constant part is false the rest does not matter.
    struct Condition {
        std::vector<ExprID> constant;
        std::vector<ExprID> changing;
    };

    /// The flow being encoded.
    struct Flow {
        int t;
        z3::expr_vector powers;      ///< d^0, d^1, ...
        std::vector<z3::expr> runs;  ///< per process
        std::unordered_map<ExprID, Polynomial> polynomials;
    };

    // --- static structure ---
    int degree(ExprID e);           ///< in time; refuses what is not polynomial
    bool changes(ExprID e) { return degree(e) > 0; }
    Condition split(const Action& transition);

    // --- polynomials of one flow ---
    const Polynomial& polynomial(ExprID e, Flow& flow);
    Polynomial build_polynomial(ExprID e, Flow& flow);
    void add_to(Polynomial& sum, const Polynomial& p, bool negate) const;
    Polynomial multiply(const Polynomial& a, const Polynomial& b) const;
    Polynomial derive(const Polynomial& p) const;
    static int degree_of(const Polynomial& p);
    z3::expr value_at_start(const Polynomial& p, Flow& flow) const;
    z3::expr value_at_end(const Polynomial& p, Flow& flow) const;

    // --- conditions of one flow ---
    /// g does not change sign, given its polynomial and its value at the ends.
    z3::expr keeps_sign(const Polynomial& g, const z3::expr& start, const z3::expr& end, Flow& flow);
    /// The truth of `e` in between; what makes it well defined goes to `steady`.
    z3::expr in_between(ExprID e, Flow& flow, z3::expr_vector& steady);
    /// The truth of a whole condition in between; asserts that it has one.
    z3::expr holds_in_between(const Condition& c, Flow& flow, z3::expr_vector& constraints);

    z3::expr at(ExprID e, int t) { return states_.convert_expr_id_to_z3(e, t); }
    z3::expr real_at(ExprID e, int t);

    const Problem& problem_;  ///< the processes and invariants, and every fluent
    const ExprPool& pool_;
    BaseEncoder& states_;
    z3::context& ctx_;
    z3::expr epsilon_;
    bool nonlinear_ = false;

    std::vector<std::pair<const Action*, Condition>> processes_;
    std::vector<std::pair<const Action*, Condition>> watched_events_;  ///< those time can enable
    std::vector<std::pair<const Action*, Condition>> invariants_;
    std::unordered_map<ExprID, std::vector<Rate>> rates_;  ///< per fluent that changes
    std::unordered_map<ExprID, int> degrees_;
};

} // namespace rantanplan
