#figure(
#table(
  columns: 8,
  align: center + horizon,
  [*Learner*], [*Knowledge*], [*Mechanism*], [*Rows*], [*Finished*], [*Adjacency F1*], [*Arrowhead F1*], [*Structural Hamming Distance*],
  [Peter Clark G Squared], [None], [Noisy Or], [250], [30/30], [0.76 ± 0.13], [0.44 ± 0.18], [9.87 ± 5.79],
  [Peter Clark G Squared], [None], [Noisy Or], [1000], [30/30], [0.93 ± 0.06], [0.61 ± 0.23], [5.43 ± 4.79],
  [Peter Clark G Squared], [None], [Noisy Or], [4000], [30/30], [0.98 ± 0.03], [0.77 ± 0.17], [2.07 ± 2.84],
  [Peter Clark G Squared], [None], [Categorical], [250], [30/30], [0.7 ± 0.11], [0.3 ± 0.16], [12.83 ± 5.71],
  [Peter Clark G Squared], [None], [Categorical], [1000], [30/30], [0.9 ± 0.08], [0.5 ± 0.2], [9.53 ± 5.63],
  [Peter Clark G Squared], [None], [Categorical], [4000], [30/30], [0.97 ± 0.04], [0.65 ± 0.17], [6.5 ± 4.96],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [250], [30/30], [0.76 ± 0.13], [0.68 ± 0.17], [7.07 ± 4.65],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [1000], [30/30], [0.93 ± 0.06], [0.87 ± 0.09], [2.57 ± 2.75],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [4000], [30/30], [0.98 ± 0.03], [0.93 ± 0.06], [0.87 ± 1.36],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [250], [30/30], [0.7 ± 0.11], [0.56 ± 0.14], [9.27 ± 4.69],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [1000], [30/30], [0.9 ± 0.08], [0.78 ± 0.13], [4.67 ± 3.7],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [4000], [30/30], [0.97 ± 0.04], [0.87 ± 0.09], [2.37 ± 2.25],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [250], [30/30], [0.81 ± 0.09], [0.4 ± 0.17], [10.77 ± 6.52],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [1000], [30/30], [0.89 ± 0.09], [0.55 ± 0.2], [8.1 ± 7.03],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [4000], [30/30], [0.91 ± 0.07], [0.54 ± 0.23], [9.1 ± 8.18],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [250], [30/30], [0.53 ± 0.16], [0.32 ± 0.13], [12.1 ± 5.26],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [1000], [30/30], [0.78 ± 0.11], [0.51 ± 0.2], [8.47 ± 4.95],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [4000], [30/30], [0.92 ± 0.08], [0.71 ± 0.17], [4.93 ± 4.39],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [250], [30/30], [0.81 ± 0.09], [0.54 ± 0.17], [9.73 ± 6.35],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [1000], [30/30], [0.89 ± 0.09], [0.65 ± 0.23], [7.53 ± 6.47],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [4000], [30/30], [0.91 ± 0.07], [0.66 ± 0.24], [8.03 ± 7.83],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [250], [30/30], [0.53 ± 0.16], [0.42 ± 0.15], [11.03 ± 4.99],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [1000], [30/30], [0.78 ± 0.11], [0.66 ± 0.16], [7.13 ± 4.26],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [4000], [30/30], [0.92 ± 0.08], [0.79 ± 0.17], [4.27 ± 4.08]
),
  caption: [Graph, assumptions hold]
)

#figure(
#table(
  columns: 11,
  align: center + horizon,
  [*Learner*], [*Knowledge*], [*Mechanism*], [*Rows*], [*Finished*], [*Identified Valid*], [*Identified Invalid*], [*Partial Covers Valid*], [*Partial All Invalid*], [*Refused Where Valid Set Exists*], [*Refused Correctly*],
  [Peter Clark G Squared], [None], [Noisy Or], [250], [30/30], [0.25 ± 0.21], [0.12 ± 0.14], [0.23 ± 0.23], [0.11 ± 0.14], [0.29 ± 0.43], [0.0 ± 0.01],
  [Peter Clark G Squared], [None], [Noisy Or], [1000], [30/30], [0.2 ± 0.25], [0.08 ± 0.13], [0.32 ± 0.34], [0.08 ± 0.13], [0.31 ± 0.42], [0.0 ± 0.01],
  [Peter Clark G Squared], [None], [Noisy Or], [4000], [30/30], [0.33 ± 0.31], [0.01 ± 0.04], [0.42 ± 0.33], [0.02 ± 0.06], [0.21 ± 0.4], [0.0 ± 0.01],
  [Peter Clark G Squared], [None], [Categorical], [250], [30/30], [0.37 ± 0.2], [0.33 ± 0.16], [0.14 ± 0.16], [0.03 ± 0.06], [0.12 ± 0.09], [0.0 ± 0.0],
  [Peter Clark G Squared], [None], [Categorical], [1000], [30/30], [0.34 ± 0.25], [0.2 ± 0.15], [0.18 ± 0.24], [0.01 ± 0.03], [0.26 ± 0.27], [0.0 ± 0.02],
  [Peter Clark G Squared], [None], [Categorical], [4000], [30/30], [0.34 ± 0.28], [0.16 ± 0.18], [0.25 ± 0.32], [0.0 ± 0.01], [0.24 ± 0.31], [0.01 ± 0.02],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [250], [30/30], [0.61 ± 0.18], [0.26 ± 0.14], [0.09 ± 0.12], [0.02 ± 0.05], [0.02 ± 0.03], [0.0 ± 0.02],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [1000], [30/30], [0.63 ± 0.24], [0.12 ± 0.1], [0.2 ± 0.19], [0.02 ± 0.07], [0.01 ± 0.03], [0.0 ± 0.0],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [4000], [30/30], [0.65 ± 0.27], [0.04 ± 0.07], [0.3 ± 0.25], [0.01 ± 0.03], [0.01 ± 0.01], [0.0 ± 0.01],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [250], [30/30], [0.48 ± 0.24], [0.28 ± 0.13], [0.19 ± 0.18], [0.0 ± 0.01], [0.04 ± 0.05], [0.0 ± 0.01],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [1000], [30/30], [0.54 ± 0.25], [0.14 ± 0.12], [0.27 ± 0.24], [0.01 ± 0.05], [0.04 ± 0.04], [0.0 ± 0.0],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [4000], [30/30], [0.57 ± 0.25], [0.09 ± 0.11], [0.3 ± 0.26], [0.0 ± 0.0], [0.03 ± 0.04], [0.0 ± 0.01],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [250], [30/30], [0.17 ± 0.18], [0.3 ± 0.2], [0.28 ± 0.29], [0.11 ± 0.14], [0.13 ± 0.08], [0.0 ± 0.02],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [1000], [30/30], [0.28 ± 0.22], [0.25 ± 0.23], [0.26 ± 0.31], [0.06 ± 0.15], [0.14 ± 0.14], [0.0 ± 0.02],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [4000], [30/30], [0.26 ± 0.25], [0.15 ± 0.13], [0.28 ± 0.26], [0.1 ± 0.14], [0.21 ± 0.2], [0.0 ± 0.01],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [250], [30/30], [0.43 ± 0.2], [0.3 ± 0.14], [0.22 ± 0.18], [0.03 ± 0.05], [0.01 ± 0.04], [0.0 ± 0.0],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [1000], [30/30], [0.35 ± 0.28], [0.2 ± 0.16], [0.37 ± 0.31], [0.04 ± 0.06], [0.04 ± 0.07], [0.0 ± 0.0],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [4000], [30/30], [0.38 ± 0.31], [0.13 ± 0.14], [0.37 ± 0.33], [0.08 ± 0.14], [0.05 ± 0.09], [0.0 ± 0.0],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [250], [30/30], [0.36 ± 0.23], [0.39 ± 0.2], [0.07 ± 0.14], [0.02 ± 0.06], [0.15 ± 0.09], [0.0 ± 0.02],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [1000], [30/30], [0.44 ± 0.29], [0.3 ± 0.23], [0.11 ± 0.17], [0.01 ± 0.02], [0.15 ± 0.15], [0.0 ± 0.02],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [4000], [30/30], [0.45 ± 0.32], [0.22 ± 0.19], [0.1 ± 0.17], [0.02 ± 0.04], [0.22 ± 0.2], [0.0 ± 0.01],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [250], [30/30], [0.53 ± 0.19], [0.33 ± 0.14], [0.11 ± 0.13], [0.0 ± 0.02], [0.02 ± 0.04], [0.0 ± 0.0],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [1000], [30/30], [0.52 ± 0.24], [0.26 ± 0.16], [0.18 ± 0.22], [0.0 ± 0.02], [0.05 ± 0.07], [0.0 ± 0.0],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [4000], [30/30], [0.55 ± 0.27], [0.17 ± 0.18], [0.2 ± 0.22], [0.02 ± 0.07], [0.06 ± 0.1], [0.0 ± 0.0]
),
  caption: [Identification, assumptions hold]
)

#figure(
#table(
  columns: 8,
  align: center + horizon,
  [*Learner*], [*Knowledge*], [*Mechanism*], [*Rows*], [*Finished*], [*Learned Set*], [*Oracle Set*], [*No Set*],
  [Peter Clark G Squared], [None], [Noisy Or], [250], [30/30], [0.06 ± 0.03], [0.05 ± 0.02], [0.06 ± 0.03],
  [Peter Clark G Squared], [None], [Noisy Or], [1000], [30/30], [0.04 ± 0.02], [0.03 ± 0.01], [0.05 ± 0.02],
  [Peter Clark G Squared], [None], [Noisy Or], [4000], [30/30], [0.01 ± 0.01], [0.01 ± 0.01], [0.05 ± 0.02],
  [Peter Clark G Squared], [None], [Categorical], [250], [30/30], [0.05 ± 0.01], [0.05 ± 0.01], [0.05 ± 0.01],
  [Peter Clark G Squared], [None], [Categorical], [1000], [30/30], [0.03 ± 0.01], [0.03 ± 0.01], [0.03 ± 0.01],
  [Peter Clark G Squared], [None], [Categorical], [4000], [30/30], [0.02 ± 0.01], [0.01 ± 0.0], [0.02 ± 0.01],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [250], [30/30], [0.06 ± 0.02], [0.05 ± 0.02], [0.06 ± 0.03],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [1000], [30/30], [0.03 ± 0.02], [0.03 ± 0.01], [0.05 ± 0.02],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [4000], [30/30], [0.01 ± 0.01], [0.01 ± 0.01], [0.05 ± 0.02],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [250], [30/30], [0.05 ± 0.01], [0.05 ± 0.01], [0.05 ± 0.01],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [1000], [30/30], [0.03 ± 0.01], [0.03 ± 0.01], [0.03 ± 0.01],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [4000], [30/30], [0.01 ± 0.01], [0.01 ± 0.0], [0.02 ± 0.01],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [250], [30/30], [0.07 ± 0.04], [0.05 ± 0.02], [0.06 ± 0.03],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [1000], [30/30], [0.1 ± 0.08], [0.03 ± 0.01], [0.05 ± 0.02],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [4000], [30/30], [0.09 ± 0.1], [0.01 ± 0.01], [0.05 ± 0.02],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [250], [30/30], [0.05 ± 0.01], [0.05 ± 0.01], [0.05 ± 0.01],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [1000], [30/30], [0.03 ± 0.01], [0.03 ± 0.01], [0.03 ± 0.01],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [4000], [30/30], [0.02 ± 0.01], [0.01 ± 0.0], [0.02 ± 0.01],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [250], [30/30], [0.07 ± 0.05], [0.05 ± 0.02], [0.06 ± 0.03],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [1000], [30/30], [0.08 ± 0.08], [0.03 ± 0.01], [0.05 ± 0.02],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [4000], [30/30], [0.07 ± 0.08], [0.01 ± 0.01], [0.05 ± 0.02],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [250], [30/30], [0.05 ± 0.01], [0.05 ± 0.01], [0.05 ± 0.01],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [1000], [30/30], [0.03 ± 0.01], [0.03 ± 0.01], [0.03 ± 0.01],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [4000], [30/30], [0.02 ± 0.01], [0.01 ± 0.0], [0.02 ± 0.01]
),
  caption: [Interventional error, assumptions hold]
)

#figure(
#table(
  columns: 6,
  align: center + horizon,
  [*Learner*], [*Knowledge*], [*Mechanism*], [*Rows*], [*Finished*], [*Learning Seconds*],
  [Peter Clark G Squared], [None], [Noisy Or], [250], [30/30], [0.11 ± 0.11],
  [Peter Clark G Squared], [None], [Noisy Or], [1000], [30/30], [0.22 ± 0.22],
  [Peter Clark G Squared], [None], [Noisy Or], [4000], [30/30], [0.3 ± 0.29],
  [Peter Clark G Squared], [None], [Categorical], [250], [30/30], [0.05 ± 0.03],
  [Peter Clark G Squared], [None], [Categorical], [1000], [30/30], [0.09 ± 0.05],
  [Peter Clark G Squared], [None], [Categorical], [4000], [30/30], [0.2 ± 0.13],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [250], [30/30], [0.1 ± 0.09],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [1000], [30/30], [0.19 ± 0.18],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [4000], [30/30], [0.31 ± 0.31],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [250], [30/30], [0.05 ± 0.03],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [1000], [30/30], [0.1 ± 0.06],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [4000], [30/30], [0.21 ± 0.13],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [250], [30/30], [0.92 ± 0.82],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [1000], [30/30], [1.26 ± 1.07],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [4000], [30/30], [1.71 ± 1.46],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [250], [30/30], [1.1 ± 0.87],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [1000], [30/30], [1.8 ± 1.28],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [4000], [30/30], [3.42 ± 2.5],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [250], [30/30], [0.91 ± 0.76],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [1000], [30/30], [1.28 ± 1.06],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [4000], [30/30], [1.84 ± 1.79],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [250], [30/30], [1.16 ± 0.95],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [1000], [30/30], [1.84 ± 1.27],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [4000], [30/30], [3.56 ± 2.67]
),
  caption: [Runtime, assumptions hold]
)

#figure(
#table(
  columns: 8,
  align: center + horizon,
  [*Learner*], [*Knowledge*], [*Mechanism*], [*Rows*], [*Finished*], [*Adjacency F1*], [*Arrowhead F1*], [*Structural Hamming Distance*],
  [Peter Clark G Squared], [None], [Noisy Or], [--], [180/180], [0.83 ± 0.13], [0.54 ± 0.21], [--],
  [Peter Clark G Squared], [None], [Categorical], [--], [180/180], [0.75 ± 0.19], [0.35 ± 0.21], [--],
  [Peter Clark G Squared], [None], [Linear Gaussian], [--], [270/270], [0.71 ± 0.14], [0.39 ± 0.21], [11.78 ± 7.73],
  [Peter Clark G Squared], [None], [Linear Non Gaussian], [--], [270/270], [0.73 ± 0.14], [0.39 ± 0.2], [12.82 ± 7.86],
  [Peter Clark G Squared], [None], [Nonlinear Additive], [--], [270/270], [0.82 ± 0.13], [0.44 ± 0.2], [9.68 ± 5.33],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [--], [180/180], [0.83 ± 0.13], [0.68 ± 0.16], [--],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [--], [180/180], [0.75 ± 0.19], [0.58 ± 0.22], [--],
  [Peter Clark G Squared], [True Order Tiers], [Linear Gaussian], [--], [270/270], [0.71 ± 0.14], [0.57 ± 0.17], [9.22 ± 6.46],
  [Peter Clark G Squared], [True Order Tiers], [Linear Non Gaussian], [--], [270/270], [0.73 ± 0.14], [0.59 ± 0.16], [9.92 ± 6.79],
  [Peter Clark G Squared], [True Order Tiers], [Nonlinear Additive], [--], [270/270], [0.82 ± 0.13], [0.67 ± 0.16], [6.11 ± 4.05],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [--], [180/180], [0.83 ± 0.11], [0.44 ± 0.22], [--],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [--], [180/180], [0.61 ± 0.22], [0.41 ± 0.21], [--],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Linear Gaussian], [--], [270/270], [0.65 ± 0.14], [0.33 ± 0.17], [12.27 ± 7.07],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Linear Non Gaussian], [--], [270/270], [0.67 ± 0.14], [0.31 ± 0.2], [13.11 ± 7.43],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Nonlinear Additive], [--], [270/270], [0.66 ± 0.17], [0.38 ± 0.2], [12.43 ± 6.93],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [--], [180/180], [0.83 ± 0.11], [0.56 ± 0.18], [--],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [--], [180/180], [0.61 ± 0.22], [0.48 ± 0.21], [--],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Linear Gaussian], [--], [270/270], [0.65 ± 0.14], [0.45 ± 0.16], [10.44 ± 6.43],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Linear Non Gaussian], [--], [270/270], [0.67 ± 0.14], [0.47 ± 0.18], [11.23 ± 6.92],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Nonlinear Additive], [--], [270/270], [0.66 ± 0.17], [0.49 ± 0.17], [9.34 ± 5.29]
),
  caption: [Graph, assumptions do not hold]
)

#figure(
#table(
  columns: 11,
  align: center + horizon,
  [*Learner*], [*Knowledge*], [*Mechanism*], [*Rows*], [*Finished*], [*Identified Valid*], [*Identified Invalid*], [*Partial Covers Valid*], [*Partial All Invalid*], [*Refused Where Valid Set Exists*], [*Refused Correctly*],
  [Peter Clark G Squared], [None], [Noisy Or], [--], [180/180], [0.23 ± 0.25], [0.09 ± 0.15], [0.31 ± 0.28], [0.16 ± 0.28], [0.15 ± 0.31], [0.06 ± 0.16],
  [Peter Clark G Squared], [None], [Categorical], [--], [180/180], [0.28 ± 0.23], [0.24 ± 0.19], [0.14 ± 0.18], [0.14 ± 0.25], [0.16 ± 0.24], [0.04 ± 0.11],
  [Peter Clark G Squared], [None], [Linear Gaussian], [--], [270/270], [0.28 ± 0.25], [0.18 ± 0.18], [0.22 ± 0.23], [0.11 ± 0.2], [0.17 ± 0.29], [0.03 ± 0.08],
  [Peter Clark G Squared], [None], [Linear Non Gaussian], [--], [270/270], [0.24 ± 0.24], [0.16 ± 0.18], [0.24 ± 0.26], [0.13 ± 0.24], [0.2 ± 0.31], [0.04 ± 0.1],
  [Peter Clark G Squared], [None], [Nonlinear Additive], [--], [270/270], [0.25 ± 0.24], [0.2 ± 0.19], [0.2 ± 0.23], [0.14 ± 0.24], [0.19 ± 0.27], [0.03 ± 0.1],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [--], [180/180], [0.45 ± 0.3], [0.24 ± 0.23], [0.22 ± 0.23], [0.08 ± 0.19], [0.01 ± 0.02], [0.0 ± 0.02],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [--], [180/180], [0.4 ± 0.25], [0.29 ± 0.19], [0.17 ± 0.21], [0.09 ± 0.23], [0.03 ± 0.1], [0.01 ± 0.03],
  [Peter Clark G Squared], [True Order Tiers], [Linear Gaussian], [--], [270/270], [0.48 ± 0.26], [0.27 ± 0.19], [0.18 ± 0.2], [0.04 ± 0.11], [0.03 ± 0.05], [0.01 ± 0.03],
  [Peter Clark G Squared], [True Order Tiers], [Linear Non Gaussian], [--], [270/270], [0.46 ± 0.28], [0.24 ± 0.21], [0.2 ± 0.23], [0.08 ± 0.19], [0.03 ± 0.07], [0.0 ± 0.02],
  [Peter Clark G Squared], [True Order Tiers], [Nonlinear Additive], [--], [270/270], [0.45 ± 0.29], [0.23 ± 0.22], [0.19 ± 0.24], [0.09 ± 0.2], [0.04 ± 0.11], [0.0 ± 0.02],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [--], [180/180], [0.18 ± 0.22], [0.21 ± 0.21], [0.27 ± 0.3], [0.2 ± 0.28], [0.11 ± 0.11], [0.03 ± 0.09],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [--], [180/180], [0.3 ± 0.23], [0.28 ± 0.22], [0.25 ± 0.24], [0.14 ± 0.25], [0.02 ± 0.06], [0.0 ± 0.02],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Linear Gaussian], [--], [270/270], [0.2 ± 0.2], [0.18 ± 0.18], [0.37 ± 0.27], [0.17 ± 0.22], [0.06 ± 0.09], [0.02 ± 0.05],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Linear Non Gaussian], [--], [270/270], [0.17 ± 0.19], [0.15 ± 0.19], [0.4 ± 0.29], [0.22 ± 0.28], [0.05 ± 0.08], [0.01 ± 0.04],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Nonlinear Additive], [--], [270/270], [0.17 ± 0.21], [0.11 ± 0.16], [0.47 ± 0.31], [0.23 ± 0.27], [0.02 ± 0.04], [0.0 ± 0.01],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [--], [180/180], [0.32 ± 0.27], [0.37 ± 0.26], [0.12 ± 0.19], [0.05 ± 0.14], [0.11 ± 0.11], [0.03 ± 0.09],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [--], [180/180], [0.4 ± 0.25], [0.38 ± 0.22], [0.13 ± 0.17], [0.05 ± 0.15], [0.03 ± 0.07], [0.0 ± 0.02],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Linear Gaussian], [--], [270/270], [0.44 ± 0.24], [0.35 ± 0.2], [0.1 ± 0.14], [0.03 ± 0.07], [0.07 ± 0.09], [0.02 ± 0.06],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Linear Non Gaussian], [--], [270/270], [0.41 ± 0.26], [0.37 ± 0.26], [0.12 ± 0.17], [0.03 ± 0.09], [0.06 ± 0.08], [0.01 ± 0.04],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Nonlinear Additive], [--], [270/270], [0.43 ± 0.26], [0.34 ± 0.24], [0.15 ± 0.18], [0.05 ± 0.12], [0.03 ± 0.05], [0.0 ± 0.02]
),
  caption: [Identification, assumptions do not hold]
)

#figure(
#table(
  columns: 8,
  align: center + horizon,
  [*Learner*], [*Knowledge*], [*Mechanism*], [*Rows*], [*Finished*], [*Learned Set*], [*Oracle Set*], [*No Set*],
  [Peter Clark G Squared], [None], [Noisy Or], [--], [180/180], [0.04 ± 0.03], [0.03 ± 0.02], [0.04 ± 0.02],
  [Peter Clark G Squared], [None], [Categorical], [--], [180/180], [0.03 ± 0.02], [0.03 ± 0.02], [0.03 ± 0.02],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [--], [180/180], [0.04 ± 0.03], [0.03 ± 0.02], [0.04 ± 0.02],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [--], [180/180], [0.03 ± 0.02], [0.03 ± 0.02], [0.03 ± 0.02],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [--], [180/180], [0.07 ± 0.08], [0.03 ± 0.02], [0.04 ± 0.02],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [--], [180/180], [0.03 ± 0.02], [0.03 ± 0.02], [0.03 ± 0.02],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [--], [180/180], [0.06 ± 0.06], [0.03 ± 0.02], [0.04 ± 0.02],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [--], [180/180], [0.03 ± 0.02], [0.03 ± 0.02], [0.03 ± 0.02]
),
  caption: [Interventional error, assumptions do not hold]
)

#figure(
#table(
  columns: 6,
  align: center + horizon,
  [*Learner*], [*Knowledge*], [*Mechanism*], [*Rows*], [*Finished*], [*Learning Seconds*],
  [Peter Clark G Squared], [None], [Noisy Or], [--], [180/180], [0.14 ± 0.18],
  [Peter Clark G Squared], [None], [Categorical], [--], [180/180], [0.08 ± 0.08],
  [Peter Clark G Squared], [None], [Linear Gaussian], [--], [270/270], [0.14 ± 0.2],
  [Peter Clark G Squared], [None], [Linear Non Gaussian], [--], [270/270], [0.16 ± 0.24],
  [Peter Clark G Squared], [None], [Nonlinear Additive], [--], [270/270], [0.16 ± 0.37],
  [Peter Clark G Squared], [True Order Tiers], [Noisy Or], [--], [180/180], [0.13 ± 0.18],
  [Peter Clark G Squared], [True Order Tiers], [Categorical], [--], [180/180], [0.08 ± 0.08],
  [Peter Clark G Squared], [True Order Tiers], [Linear Gaussian], [--], [270/270], [0.14 ± 0.18],
  [Peter Clark G Squared], [True Order Tiers], [Linear Non Gaussian], [--], [270/270], [0.16 ± 0.23],
  [Peter Clark G Squared], [True Order Tiers], [Nonlinear Additive], [--], [270/270], [0.16 ± 0.37],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Noisy Or], [--], [180/180], [0.9 ± 0.91],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Categorical], [--], [180/180], [1.33 ± 1.56],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Linear Gaussian], [--], [270/270], [2.44 ± 2.42],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Linear Non Gaussian], [--], [270/270], [2.26 ± 2.33],
  [Greedy Equivalence Search Bayesian Dirichlet], [None], [Nonlinear Additive], [--], [270/270], [2.03 ± 2.01],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Noisy Or], [--], [180/180], [0.87 ± 0.86],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Categorical], [--], [180/180], [1.32 ± 1.58],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Linear Gaussian], [--], [270/270], [2.45 ± 2.52],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Linear Non Gaussian], [--], [270/270], [2.27 ± 2.29],
  [Greedy Equivalence Search Bayesian Dirichlet], [True Order Tiers], [Nonlinear Additive], [--], [270/270], [2.06 ± 2.0]
),
  caption: [Runtime, assumptions do not hold]
)

#figure(
#table(
  columns: 8,
  align: center + horizon,
  [*Measurement*], [*Learners*], [*Test*], [*Dataset Count*], [*Mean Difference*], [*Statistic*], [*P Value*], [*Holm Adjusted P Value*],
  [adjacency F1 (none)], [PC (G²), GES (BDeu)], [Wilcoxon signed-rank], [180], [0.0658], [1550.0000], [0.0000], [0.0000],
  [arrowhead F1 (none)], [PC (G²), GES (BDeu)], [Wilcoxon signed-rank], [162], [0.0476], [3754.0000], [0.0071], [0.0142],
  [SHD (none)], [PC (G²), GES (BDeu)], [Wilcoxon signed-rank], [180], [-1.2056], [4487.0000], [0.0366], [0.0366],
  [identified, invalid (none)], [PC (G²), GES (BDeu)], [Wilcoxon signed-rank], [180], [-0.0703], [3185.5000], [0.0000], [0.0001],
  [adjacency F1 (tiers of the true order)], [PC (G²), GES (BDeu)], [Wilcoxon signed-rank], [180], [0.0658], [1550.0000], [0.0000], [0.0000],
  [arrowhead F1 (tiers of the true order)], [PC (G²), GES (BDeu)], [Wilcoxon signed-rank], [179], [0.1595], [983.5000], [0.0000], [0.0000],
  [SHD (tiers of the true order)], [PC (G²), GES (BDeu)], [Wilcoxon signed-rank], [180], [-3.4889], [648.0000], [0.0000], [0.0000],
  [identified, invalid (tiers of the true order)], [PC (G²), GES (BDeu)], [Wilcoxon signed-rank], [180], [-0.1232], [1013.5000], [0.0000], [0.0000]
),
  caption: [Paired tests, assumptions hold]
)

#figure(
#table(
  columns: 3,
  align: center + horizon,
  [*Mechanism*], [*Variance Sortability*], [*Coefficient Of Determination Sortability*],
  [Linear Gaussian], [0.97 ± 0.04], [0.8 ± 0.15],
  [Linear Non Gaussian], [0.97 ± 0.04], [0.78 ± 0.17],
  [Nonlinear Additive], [0.92 ± 0.07], [0.56 ± 0.24]
),
  caption: [Sortability of the continuous datasets]
)
