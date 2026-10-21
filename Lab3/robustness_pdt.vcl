type State = Tensor Real [6]

dv_x = 0
dv_y = 1
d_omega = 2
d_theta = 3
d_x = 4
d_y = 5

@network
model : State -> Tensor Real [1]

@parameter
epsilon : Real

@parameter
delta : Real

validState : State -> Bool
validState x = forall i . 0 <= x ! i <= 1

boundedByEpsilon : State -> Bool
boundedByEpsilon x = forall i . -epsilon <= x ! i <= epsilon

--------------------------------------------------------------------------------
-- Property 0: Local epsilon-ball robustness around training points
--------------------------------------------------------------------------------

robustAround : State -> Real -> Bool
robustAround state label = forall perturbation .
    let perturbedState = state - perturbation in
    let diff = model perturbedState ! 0 - label in
    boundedByEpsilon perturbation and validState perturbedState =>
    -delta <= diff and diff <= delta

@parameter(infer=True)
n : Nat

@dataset
trainingStates : Vector State n

@dataset
trainingLabels : Vector Real n

@property
robust : Vector Bool n
robust = foreach i . robustAround (trainingStates ! i) (trainingLabels ! i)

--------------------------------------------------------------------------------
-- Properties 1-2: flight envelope around the target line
--------------------------------------------------------------------------------
-- Written in normalised units around the target line of THIS dataset, which is
-- x + y = 1 (fitted to the rows where the controller switches: y = -0.992 x + 0.991).
-- The old version converted x and y back to positions with the scaling numbers
-- of the original 360-row dataset, which puts the line in the wrong place
-- (y = -0.899 x + 0.898) for this data.
-- ystar is the distance from the line in x + y units: 0 is the line, and the
-- valid inputs reach at most 1 on either side (so a critical ystar of 1.0
-- means nothing was proved).
--
-- Property 3 (near the line + intermediate pitch -> safe output) is dropped:
-- its pitch band also used the old scaling, and in that region the real
-- controller uses the full 0-1 range, so the data gives it no useful bound.

@parameter
ystar : Real

droneFarAboveLine : State -> Bool
droneFarAboveLine x = x ! d_x + x ! d_y >= 1 + ystar

droneFarBelowLine : State -> Bool
droneFarBelowLine x = x ! d_x + x ! d_y <= 1 - ystar

-- Training uses "foreach state" versions: Vehicle 0.28 cannot compile the
-- "forall" versions (conditions mixing x and y) into a loss, so the training
-- code searches for the worst states itself and passes them in.

-- Property 1: far above the line -> pitch down (output >= 0.5)
prop1Around : State -> Bool
prop1Around x = droneFarAboveLine x => model x ! 0 >= 0.5

@property
property1 : Vector Bool n
property1 = foreach i . prop1Around (trainingStates ! i)

-- Property 2: far below the line -> pitch up (output <= 0.5)
prop2Around : State -> Bool
prop2Around x = droneFarBelowLine x => model x ! 0 <= 0.5

@property
property2 : Vector Bool n
property2 = foreach i . prop2Around (trainingStates ! i)

--------------------------------------------------------------------------------
-- Differentiable logic: additive QLL with trueElement = 0.0 for batch loss
--------------------------------------------------------------------------------

p : Real
p = 2.0

qllAdditive : DifferentiableTensorLogic
qllAdditive =
  { trueElement                = 0.0
  , falseElement               = 1000.0
  , pointwiseNegation          = \x -> -x
  , pointwiseConjunction       = \{dims} x y -> (const (1/p) dims) * log(exp(const p dims * x) + exp(const p dims * y))
  , pointwiseDisjunction       = \{dims} x y -> -(const (1/p) dims) * log(exp(const (-p) dims * x) + exp(const (-p) dims * y))
  , pointwiseLessThan          = \x y -> x - y
  , pointwiseLessEqualThan     = \x y -> x - y
  , pointwiseGreaterThan       = \x y -> y - x
  , pointwiseGreaterEqualThan  = \x y -> y - x
  , pointwiseEqual             = \x y -> max (x - y) (y - x)
  , pointwiseNotEqual          = \x y -> - max (x - y) (y - x)
  , reduceConjunction          = \{dims} xs -> (1/p) * log(reduceAdd (exp (const p dims * xs)))
  , reduceDisjunction          = \{dims} xs -> (1/p) * log(reduceAdd (exp (const (-p) dims * xs)))
  }
