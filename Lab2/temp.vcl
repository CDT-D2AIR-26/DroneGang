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
@parameter(infer=True) n : Nat
@dataset trainingImages : Vector Image n
@dataset trainingLabels : Vector (Tensor Real [1]) n
@property
robust : Vector Bool n
robust = foreach i . robustAround (trainingImages ! i) (trainingLabels ! i)
