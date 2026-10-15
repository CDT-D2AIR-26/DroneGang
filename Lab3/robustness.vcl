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
-- Global Properties based on SAIV_2025_Alsomitra Github Repo
--------------------------------------------------------------------------------

@parameter
ystar : Real

droneFarAboveLine : State -> Bool
droneFarAboveLine x =
    (x ! d_y * 45.878638794593570) - 41.681405266088724 >= -((x ! d_x * 41.232296222734604) + 0.482420778264618) + ystar

@property
property1 : Bool
property1 = forall x . validState x and droneFarAboveLine x => model x ! 0 >= 0.5

droneFarBelowLine : State -> Bool
droneFarBelowLine x =
    (x ! d_y * 45.878638794593570) - 41.681405266088724 <= -((x ! d_x * 41.232296222734604) + 0.482420778264618) - ystar

@property
property2 : Bool
property2 = forall x . validState x and droneFarBelowLine x => model x ! 0 <= 0.5

intermediatePitch : State -> Bool
intermediatePitch x =
    -0.796 <= (x ! d_theta * 0.900476013359655) - 0.968478529510599 <= -0.743

closeToLine : State -> Bool
closeToLine x =
    (x ! d_y * 45.878638794593570) - 41.681405266088724 >= -((x ! d_x * 41.232296222734604) + 0.482420778264618) - ystar and
    (x ! d_y * 45.878638794593570) - 41.681405266088724 <= -((x ! d_x * 41.232296222734604) + 0.482420778264618) + ystar

@property
property3 : Bool
property3 = forall x . validState x and intermediatePitch x and closeToLine x => -0.1 <= model x ! 0 <= 1.1

--------------------------------------------------------------------------------
-- Operational Flight Envelope Properties (Realistic Aerodynamic Coupling)
--------------------------------------------------------------------------------

operationalFlightEnvelope : State -> Bool
operationalFlightEnvelope x =
    0.05 <= x ! dv_x and x ! dv_x <= 0.95 and
    0.10 <= x ! dv_y and x ! dv_y <= 0.95 and
    0.10 <= x ! d_omega and x ! d_omega <= 0.90 and
    0.10 <= x ! d_theta and x ! d_theta <= 0.90 and
    0.00 <= x ! d_x and x ! d_x <= 1.00 and
    0.00 <= x ! d_y and x ! d_y <= 1.00

@property
operationalProperty1 : Bool
operationalProperty1 = forall x . validState x and operationalFlightEnvelope x and droneFarAboveLine x => model x ! 0 >= 0.5

@property
operationalProperty2 : Bool
operationalProperty2 = forall x . validState x and operationalFlightEnvelope x and droneFarBelowLine x => model x ! 0 <= 0.5

