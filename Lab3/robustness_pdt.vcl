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

@parameter
ystar : Real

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
-- Property 1: Drone far above line -> pitch down (output >= 0.5)
--------------------------------------------------------------------------------

droneFarAboveLine : State -> Bool
droneFarAboveLine x =
    (x ! d_y * 45.878638794593570) - 41.681405266088724 >= -((x ! d_x * 41.232296222734604) + 0.482420778264618) + ystar

prop1Around : State -> Bool
prop1Around x =
    droneFarAboveLine x => model x ! 0 >= 0.5

@property
property1 : Vector Bool n
property1 = foreach i . prop1Around (trainingStates ! i)

--------------------------------------------------------------------------------
-- Property 2: Drone far below line -> pitch up (output <= 0.5)
--------------------------------------------------------------------------------

droneFarBelowLine : State -> Bool
droneFarBelowLine x =
    (x ! d_y * 45.878638794593570) - 41.681405266088724 <= -((x ! d_x * 41.232296222734604) + 0.482420778264618) - ystar

prop2Around : State -> Bool
prop2Around x =
    droneFarBelowLine x => model x ! 0 <= 0.5

@property
property2 : Vector Bool n
property2 = foreach i . prop2Around (trainingStates ! i)

--------------------------------------------------------------------------------
-- Property 3: Close to line & intermediate pitch -> safe control (-0.1 <= output <= 1.1)
--------------------------------------------------------------------------------

intermediatePitch : State -> Bool
intermediatePitch x =
    -0.796 <= (x ! d_theta * 0.900476013359655) - 0.968478529510599 and
    (x ! d_theta * 0.900476013359655) - 0.968478529510599 <= -0.743

closeToLine : State -> Bool
closeToLine x =
    (x ! d_y * 45.878638794593570) - 41.681405266088724 >= -((x ! d_x * 41.232296222734604) + 0.482420778264618) - ystar and
    (x ! d_y * 45.878638794593570) - 41.681405266088724 <= -((x ! d_x * 41.232296222734604) + 0.482420778264618) + ystar

prop3Around : State -> Bool
prop3Around x =
    intermediatePitch x and closeToLine x =>
    -0.1 <= model x ! 0 and model x ! 0 <= 1.1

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
