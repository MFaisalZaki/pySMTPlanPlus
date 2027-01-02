#pragma once

#include "../problem/problem.hpp"

namespace rantanplan {

/**
 * @brief How many rounds of events one instant can need.
 *
 * All events enabled in a state fire together, and may enable others, which
 * fire in the next round. The rounds are at most the longest chain e1 -> e2 ->
 * ... in which each event can enable the next. Where events can enable each
 * other in a cycle (or an event itself, such as a bounce that reverses a
 * velocity) no such bound exists, and each event of the cycle is counted once,
 * and one round more; that is enough unless the cycle goes round again.
 *
 * Too few rounds can lose plans and never makes a wrong one: a state in which
 * an event is still enabled after the last round is not allowed.
 */
int event_cascade_rounds(const Problem& events);

} // namespace rantanplan
