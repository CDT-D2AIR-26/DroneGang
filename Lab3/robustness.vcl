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
-- Robustness: small input changes around test points -> small output change
--------------------------------------------------------------------------------

robustAround : State -> Tensor Real [1] -> Bool
robustAround state output =
    forall perturbation .
        let perturbedState = state - perturbation in
        boundedByEpsilon perturbation and validState perturbedState =>
        -delta <= model perturbedState ! 0 - output ! 0 <= delta

@parameter(infer=True)
n : Nat

@dataset
trainingStates : Vector State n

@dataset
trainingLabels : Vector (Tensor Real [1]) n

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

-- Property 1: far above the line -> pitch down (output >= 0.5)
@property
property1 : Bool
property1 = forall x . validState x and droneFarAboveLine x => model x ! 0 >= 0.5

-- Property 2: far below the line -> pitch up (output <= 0.5)
@property
property2 : Bool
property2 = forall x . validState x and droneFarBelowLine x => model x ! 0 <= 0.5
