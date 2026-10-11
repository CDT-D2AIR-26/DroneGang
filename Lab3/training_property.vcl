type State = Tensor Real [6]

@network
model : State -> Tensor Real [1]

@parameter
epsilon : Real

@parameter
delta : Real

@parameter(infer=True)
n : Nat

@dataset
trainingStates : Vector State n

@dataset
trainingLabels : Vector (Tensor Real [1]) n

boundedByEpsilon : State -> Bool
boundedByEpsilon x = forall i . -epsilon <= x ! i <= epsilon

validState : State -> Bool
validState x = forall i . 0 <= x ! i <= 1

robustAround : State -> Tensor Real [1] -> Bool
robustAround state output =
    forall perturbation .
        let perturbedState = state - perturbation in
        boundedByEpsilon perturbation and validState perturbedState =>
        -delta <= model perturbedState ! 0 - output ! 0 <= delta

@property
robust : Vector Bool n
robust = foreach i . robustAround (trainingStates ! i) (trainingLabels ! i)
