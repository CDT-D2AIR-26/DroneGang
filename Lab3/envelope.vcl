-- Flight-envelope properties in normalised units, following the supervisor's
-- suggestion: plot the data as (x + y) against e_x and find, for each ystar,
-- the strictest output limit the network provably respects.
--
-- In the data, x + y = 1 is the target line: well above it (x + y >= 1.2)
-- e_x is always 1, well below it (x + y <= 0.9) e_x is always 0.

type State = Tensor Real [6]

d_x = 4
d_y = 5

@network
model : State -> Tensor Real [1]

-- Distance threshold on x + y (normalised)
@parameter
ystar : Real

-- Output limit on e_x (normalised)
@parameter
limit : Real

-- The simulator clips e_x to the actuator limits, which are 0 and 1 after
-- normalisation, so check the output the drone actually receives.
actuated : State -> Real
actuated x = min 1 (max 0 (model x ! 0))

validState : State -> Bool
validState x = forall i . 0 <= x ! i <= 1

-- P1: far above the line (x + y >= ystar) -> output at least `limit` (pitch down)
@property
aboveLine : Bool
aboveLine = forall x . validState x and x ! d_x + x ! d_y >= ystar => actuated x >= limit

-- P2: far below the line (x + y <= ystar) -> output at most `limit` (pitch up)
@property
belowLine : Bool
belowLine = forall x . validState x and x ! d_x + x ! d_y <= ystar => actuated x <= limit
