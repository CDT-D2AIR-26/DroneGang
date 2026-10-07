type Image = Tensor Real [6]

@network
model : Image -> Tensor Real [1]

@parameter
epsilon : Real

@parameter
delta : Real

validImage : Image -> Bool
validImage x = forall i . 0 <= x ! i <= 1

boundedByEpsilon : Image -> Bool
boundedByEpsilon x = forall i . -epsilon <= x ! i <= epsilon

robustAround : Image -> Tensor Real [1] -> Bool
robustAround image output =
    forall perturbation .
        let perturbedImage = image - perturbation in
        boundedByEpsilon perturbation and validImage perturbedImage =>
        -delta <= model perturbedImage ! 0 - output ! 0 <= delta

@parameter(infer=True)
n : Nat

@dataset
trainingImages : Vector Image n

@dataset
trainingLabels : Vector (Tensor Real [1]) n

@property
robust : Vector Bool n
robust = foreach i . robustAround (trainingImages ! i) (trainingLabels ! i)

--------------------------------------------------------------------------------
-- Global Properties based on SAIV_2025_Alsomitra Github Repo
--------------------------------------------------------------------------------

@parameter
ystar : Real

droneFarAboveLine : Image -> Bool
droneFarAboveLine x =
    (x ! 5 * 45.878638794593570) - 41.681405266088724 >= -((x ! 4 * 41.232296222734604) + 0.482420778264618) + ystar

@property
property1 : Bool
property1 = forall x . validImage x and droneFarAboveLine x => model x ! 0 >= 0.5

droneFarBelowLine : Image -> Bool
droneFarBelowLine x =
    (x ! 5 * 45.878638794593570) - 41.681405266088724 <= -((x ! 4 * 41.232296222734604) + 0.482420778264618) - ystar

@property
property2 : Bool
property2 = forall x . validImage x and droneFarBelowLine x => model x ! 0 <= 0.5

intermediatePitch : Image -> Bool
intermediatePitch x =
    -0.796 <= (x ! 3 * 0.900476013359655) - 0.968478529510599 <= -0.743

closeToLine : Image -> Bool
closeToLine x =
    (x ! 5 * 45.878638794593570) - 41.681405266088724 >= -((x ! 4 * 41.232296222734604) + 0.482420778264618) - ystar and
    (x ! 5 * 45.878638794593570) - 41.681405266088724 <= -((x ! 4 * 41.232296222734604) + 0.482420778264618) + ystar

@property
property3 : Bool
property3 = forall x . validImage x and intermediatePitch x and closeToLine x => -0.1 <= model x ! 0 <= 1.1

