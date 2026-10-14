-- Property-driven training spec for the supervisor's flight envelope, in
-- normalised units (x + y = 1 is the target line). The thresholds come from
-- the data: above x + y = 1.2 every row has e_x = 1, below x + y = 0.9 every
-- row has e_x = 0, so training towards these rules never fights the labels.
--
-- Written as "foreach training state" (not "forall"): Vehicle 0.28 cannot
-- compile a forall over conditions that mix two inputs into a loss, so the
-- training code searches for the worst states itself and passes them in.

type State = Tensor Real [6]

d_x = 4
d_y = 5

@network
model : State -> Tensor Real [1]

@parameter
ystarAbove : Real

@parameter
ystarBelow : Real

@parameter
limitAbove : Real

@parameter
limitBelow : Real

@parameter(infer=True)
n : Nat

@dataset
trainingStates : Vector State n

-- P1: far above the line -> pitch down (e_x at least limitAbove)
aboveRule : State -> Bool
aboveRule x = x ! d_x + x ! d_y >= ystarAbove => model x ! 0 >= limitAbove

@property
aboveLine : Vector Bool n
aboveLine = foreach i . aboveRule (trainingStates ! i)

-- P2: far below the line -> pitch up (e_x at most limitBelow)
belowRule : State -> Bool
belowRule x = x ! d_x + x ! d_y <= ystarBelow => model x ! 0 <= limitBelow

@property
belowLine : Vector Bool n
belowLine = foreach i . belowRule (trainingStates ! i)

--------------------------------------------------------------------------------
-- Differentiable logic: additive QLL with trueElement = 0.0 (as robustness_pdt.vcl)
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
