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
-- Properties 1-3: flight envelope around the target line (Colin's y* properties)
--------------------------------------------------------------------------------
-- Written in normalised units around the target line of THIS dataset, which is
-- x + y = 1 (fitted to the rows where the controller switches: y = -0.992 x + 0.991).
-- The old version converted x and y back to positions with the scaling numbers
-- of the original 360-row dataset, which puts the line in the wrong place
-- (y = -0.899 x + 0.898) for this data.
-- ystar is the distance from the line in x + y units: 0 is the line, and the
-- valid inputs reach at most 1 on either side (so a critical ystar of 1.0
-- means nothing was proved).

@parameter
ystar : Real

-- Output limits for properties 1-2 in training. Colin's properties use 0.5,
-- and verification (robustness.vcl) checks 0.5. Training can ask for more:
-- with Colin's envelope limits (>= 0.95 far above, <= 0.05 far below) the
-- network learns to pitch fully down / up away from the line, which the data
-- always does there. With only 0.5 it settles at e_x ~ 0.8 above the line and
-- glides parallel to it in closed loop (Lab 5).
@parameter
limitAbove : Real

@parameter
limitBelow : Real

droneFarAboveLine : State -> Bool
droneFarAboveLine x = x ! d_x + x ! d_y >= 1 + ystar

droneFarBelowLine : State -> Bool
droneFarBelowLine x = x ! d_x + x ! d_y <= 1 - ystar

-- Training uses "foreach state" versions: Vehicle 0.28 cannot compile the
-- "forall" versions (conditions mixing x and y) into a loss, so the training
-- code searches for the worst states itself and passes them in.

-- Property 1: far above the line -> pitch down (output >= limitAbove)
prop1Around : State -> Bool
prop1Around x = droneFarAboveLine x => model x ! 0 >= limitAbove

@property
property1 : Vector Bool n
property1 = foreach i . prop1Around (trainingStates ! i)

-- Property 2: far below the line -> pitch up (output <= limitBelow)
prop2Around : State -> Bool
prop2Around x = droneFarBelowLine x => model x ! 0 <= limitBelow

@property
property2 : Vector Bool n
property2 = foreach i . prop2Around (trainingStates ! i)

-- Property 3 (Colin's): close to the line and at an intermediate pitch -> no
-- extreme output. Colin's pitch band is -0.796 <= theta <= -0.743 rad; with
-- the normalisation Lab 5 uses (Colin's constants, theta = theta_n *
-- 0.900476013359655 - 0.968478529510599) that is 0.19154 <= theta_n <= 0.25040.
-- Unlike properties 1-2 it gets harder as ystar grows (the region is bigger),
-- so its sweep reports the LARGEST ystar proved.

intermediatePitch : State -> Bool
intermediatePitch x = 0.19154150355108912 <= x ! d_theta <= 0.2503992623516354

closeToLine : State -> Bool
closeToLine x = 1 - ystar <= x ! d_x + x ! d_y <= 1 + ystar

prop3Around : State -> Bool
prop3Around x = intermediatePitch x and closeToLine x => -0.1 <= model x ! 0 <= 1.1

@property
property3 : Vector Bool n
property3 = foreach i . prop3Around (trainingStates ! i)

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
