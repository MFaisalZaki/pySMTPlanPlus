#pragma once

#include "parallelism_strategy.hpp"

namespace rantanplan {

/**
 * @brief Event semantics: every enabled event happens, and all at once.
 *
 * The encoder says that an event implies its precondition; this adds the
 * converse. With ChainedGroundedEncoder, which reads values in the state before
 * the step and adds up increases, a step is one round of events.
 *
 * Events that happen together must agree on what they do: assign a fluent the
 * same value, or only increase and decrease it. What the encoder would make
 * of any other pair depends on the order of the events, so a state that enables
 * one is not allowed (PDDL+ leaves it undefined).
 */
class EventSemantics : public ParallelismStrategy {
public:
    z3::expr encode_parallelism(int timestep) override;
    std::string get_name() const override { return "EventSemantics"; }
    const InterferenceOracle* get_interference_analyzer() const override { return nullptr; }
    bool allows_concurrent_actions() const override { return true; }

private:
    /// No two events of the step disagree.
    void encode_agreement(int timestep, z3::expr_vector& constraints);
};

} // namespace rantanplan
